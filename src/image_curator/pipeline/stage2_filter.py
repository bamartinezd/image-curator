"""Stage 2 — Hard filters by bucket.

For each indexed photo, decide which bucket it belongs to:

  - 'instagram'  -> vertical or square, >= min_short_side, aspect ratio in
                    [4:5, 9:16, 1:1] within tolerance.
  - 'wallpaper'  -> horizontal, >= min_long_side AND >= min_short_side,
                    aspect ratio in [16:9, 21:9] within tolerance.
  - 'reject'     -> does not satisfy either bucket.

The decision is recorded in `bucket` and `bucket_reasons` (JSON array of
human-readable strings). No ML, no GPU - pure SQL/Python; runs in seconds
even on 12k photos.

Resume-safe: re-running clears prior decisions for indexed photos and
re-evaluates them, so changing thresholds in config.toml just requires
`curator filter` again (no full re-index).
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING

from image_curator.core import db as db_mod

if TYPE_CHECKING:
    from image_curator.core.config import BucketConfig, Config


# --------------------------------------------------------------------------- #
# Pure decision logic - no DB, easy to test                                   #
# --------------------------------------------------------------------------- #

def matches_aspect(
    aspect_ratio,
    targets,
    tolerance,
):
    """Return the closest target if `aspect_ratio` is within tolerance, else None."""
    if aspect_ratio is None:
        return None
    for t in targets:
        if abs(aspect_ratio - t) <= tolerance:
            return t
    return None


def decide_bucket(
    *,
    width,
    height,
    aspect_ratio,
    instagram,
    wallpaper,
):
    """Return (bucket_name, reasons) for one photo. Pure function."""
    reasons = []

    if not width or not height or aspect_ratio is None:
        return ("reject", ["missing_or_invalid_dimensions"])

    short_side = min(width, height)
    long_side = max(width, height)

    # Try Instagram first
    if instagram is not None:
        match = matches_aspect(
            aspect_ratio,
            instagram.target_aspect_ratios,
            instagram.aspect_ratio_tolerance,
        )
        if match is not None and short_side >= instagram.min_short_side:
            return (
                "instagram",
                [
                    "aspect_ratio={:.4f} within tolerance of {}".format(aspect_ratio, match),
                    "short_side={} >= {}".format(short_side, instagram.min_short_side),
                ],
            )
        if match is None:
            reasons.append(
                "instagram: aspect_ratio={:.4f} not within tolerance {} of any of {}".format(
                    aspect_ratio, instagram.aspect_ratio_tolerance, instagram.target_aspect_ratios
                )
            )
        else:
            reasons.append(
                "instagram: short_side={} < required {}".format(
                    short_side, instagram.min_short_side
                )
            )

    # Then Wallpaper
    if wallpaper is not None:
        match = matches_aspect(
            aspect_ratio,
            wallpaper.target_aspect_ratios,
            wallpaper.aspect_ratio_tolerance,
        )
        if (
            match is not None
            and long_side >= wallpaper.min_long_side
            and short_side >= wallpaper.min_short_side
        ):
            return (
                "wallpaper",
                [
                    "aspect_ratio={:.4f} within tolerance of {}".format(aspect_ratio, match),
                    "long_side={} >= {}".format(long_side, wallpaper.min_long_side),
                    "short_side={} >= {}".format(short_side, wallpaper.min_short_side),
                ],
            )
        if match is None:
            reasons.append(
                "wallpaper: aspect_ratio={:.4f} not within tolerance {} of any of {}".format(
                    aspect_ratio, wallpaper.aspect_ratio_tolerance, wallpaper.target_aspect_ratios
                )
            )
        elif long_side < wallpaper.min_long_side:
            reasons.append(
                "wallpaper: long_side={} < required {}".format(
                    long_side, wallpaper.min_long_side
                )
            )
        elif short_side < wallpaper.min_short_side:
            reasons.append(
                "wallpaper: short_side={} < required {}".format(
                    short_side, wallpaper.min_short_side
                )
            )

    return ("reject", reasons or ["no_bucket_matched"])


# --------------------------------------------------------------------------- #
# Orchestrator                                                                #
# --------------------------------------------------------------------------- #

def run(cfg):
    """Apply hard filters to every indexed photo and tag its bucket."""
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
    )

    console = Console()
    console.print("[bold]Stage 2 - Filter[/bold]")

    conn = db_mod.connect(cfg.paths.database)

    # Reset prior decisions so re-runs respect updated thresholds. Downstream
    # state (dedup_status, scores) is preserved - quality didn't change just
    # because we tweaked the cutoff.
    conn.execute("""
        UPDATE photos SET
            bucket = NULL,
            bucket_reasons = NULL,
            filtered_at = NULL
        WHERE indexed_at IS NOT NULL
    """)
    conn.commit()

    rows = conn.execute("""
        SELECT id, width, height, aspect_ratio
        FROM photos
        WHERE indexed_at IS NOT NULL
    """).fetchall()

    if not rows:
        console.print("[yellow]No indexed photos to filter. Run `curator index` first.[/yellow]")
        conn.close()
        return

    console.print("  evaluating {} photos...".format(len(rows)))

    instagram_cfg = cfg.buckets.get("instagram")
    wallpaper_cfg = cfg.buckets.get("wallpaper")

    counts = {"instagram": 0, "wallpaper": 0, "reject": 0}
    updates = []
    now = datetime.now().isoformat(timespec="seconds")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("/"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("filtering", total=len(rows))
        for r in rows:
            bucket, reasons = decide_bucket(
                width=r["width"],
                height=r["height"],
                aspect_ratio=r["aspect_ratio"],
                instagram=instagram_cfg,
                wallpaper=wallpaper_cfg,
            )
            counts[bucket] += 1
            updates.append((bucket, json.dumps(reasons), now, r["id"]))
            progress.advance(task)

    with db_mod.transaction(conn):
        conn.executemany(
            "UPDATE photos SET bucket = ?, bucket_reasons = ?, filtered_at = ? WHERE id = ?",
            updates,
        )

    conn.close()

    console.print(
        "[bold]Result:[/bold] [cyan]{}[/cyan] instagram, [cyan]{}[/cyan] wallpaper, "
        "[dim]{}[/dim] reject".format(counts["instagram"], counts["wallpaper"], counts["reject"])
    )
