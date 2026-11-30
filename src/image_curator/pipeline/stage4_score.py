"""Stage 4 - Aesthetic and technical scoring with ML models (pyiqa).

Runs each model in cfg.scoring.models on every photo that:
  - has bucket in ('instagram', 'wallpaper'), AND
  - has dedup_status = 'unique', AND
  - has score for that model still NULL (resume-safe).

Models supported (via pyiqa):
  - 'nima'     -> score_nima_aesthetic (range 1..10)
  - 'musiq'    -> score_musiq          (range 0..100, KonIQ scale)
  - 'clipiqa'  -> score_clipiqa        (range 0..1)

After per-model scores are written, computes:
  score_composite = sum(weight_i * normalized_i) / sum(weight_i present)

Each raw score is normalized to [0, 1] using the model's published range. If
some models are missing (e.g., user disabled MUSIQ), the composite re-normalizes
the available weights so the result still lands in [0, 1].

Resume-safe: if interrupted, re-running picks up the next un-scored photo.
DB writes are batched per model run to bound memory and avoid losing work.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from image_curator.core import db as db_mod

if TYPE_CHECKING:
    from image_curator.core.config import Config


# --------------------------------------------------------------------------- #
# Constants - model metadata                                                  #
# --------------------------------------------------------------------------- #

# Published score ranges for the supported models. Used for normalization.
MODEL_RANGES = {
    "nima":            (1.0, 10.0),
    "musiq":           (0.0, 100.0),
    "clipiqa":         (0.0, 1.0),
    "nima-vgg16-ava":  (1.0, 10.0),
}

# Map cfg.scoring.models entry -> DB column to write the raw score into.
MODEL_TO_COLUMN = {
    "nima":           "score_nima_aesthetic",
    "musiq":          "score_musiq",
    "clipiqa":        "score_clipiqa",
    "nima-vgg16-ava": "score_nima_aesthetic",  # alternative aesthetic
}

# Map cfg.scoring.models entry -> field name on cfg.scoring.weights.
MODEL_TO_WEIGHT_FIELD = {
    "nima":           "nima_aesthetic",
    "musiq":          "musiq",
    "clipiqa":        "clipiqa",
    "nima-vgg16-ava": "nima_aesthetic",
}


# --------------------------------------------------------------------------- #
# Pure functions - testable without torch/pyiqa                                #
# --------------------------------------------------------------------------- #

def normalize_score(value, model_name):
    """Normalize a raw model output to [0, 1]. Returns None if value is None.

    Clamps to the [0, 1] range so out-of-range model outputs don't poison the
    composite (some models occasionally emit values slightly outside their
    published range due to floating-point drift).
    """
    if value is None:
        return None
    lo, hi = MODEL_RANGES.get(model_name, (0.0, 1.0))
    if hi == lo:
        return 0.0
    norm = (float(value) - lo) / (hi - lo)
    return max(0.0, min(1.0, norm))


def compute_composite(scores, weights_by_model):
    """Compute the weighted composite score in [0, 1].

    Args:
      scores:           dict model_name -> raw score (or None if not run).
      weights_by_model: dict model_name -> weight (float).

    Re-normalizes weights across the subset of models that did produce a score,
    so a missing model doesn't artificially deflate the composite.

    Returns 0.0 if no scores are available.
    """
    total_weight = 0.0
    weighted_sum = 0.0
    for name, raw in scores.items():
        if raw is None:
            continue
        w = weights_by_model.get(name, 0.0)
        if w <= 0:
            continue
        norm = normalize_score(raw, name)
        if norm is None:
            continue
        total_weight += w
        weighted_sum += w * norm
    if total_weight <= 0:
        return 0.0
    return weighted_sum / total_weight


def select_device(requested):
    """Resolve 'auto' / 'cuda' / 'cpu' to the actual torch device string.

    Imported lazily to keep this function callable from tests that have torch
    available; if torch is missing entirely, returns the requested string and
    lets the caller fail at the actual model call.
    """
    if requested in (None, "", "auto"):
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return requested


# --------------------------------------------------------------------------- #
# Orchestrator                                                                #
# --------------------------------------------------------------------------- #

def run(cfg, *, device=None, resume=True):
    """Score every eligible photo with the configured ML models."""
    # Heavy imports done lazily so the module can be imported (and these pure
    # helpers tested) without torch / pyiqa / Pillow installed.
    import pyiqa
    import torch  # noqa: F401  (pyiqa needs it; we keep the import explicit)
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    console = Console()
    console.print("[bold]Stage 4 - Score (ML)[/bold]")

    resolved_device = select_device(device or cfg.scoring.device)
    console.print("  device: [cyan]{}[/cyan]".format(resolved_device))
    console.print("  models: [cyan]{}[/cyan]".format(cfg.scoring.models))

    # Validate that every configured model has a column we can write to.
    unknown = [m for m in cfg.scoring.models if m not in MODEL_TO_COLUMN]
    if unknown:
        raise ValueError(
            "Unknown model(s) in config.scoring.models: {}. Supported: {}".format(
                unknown, sorted(MODEL_TO_COLUMN.keys())
            )
        )

    conn = db_mod.connect(cfg.paths.database)

    # Build the candidate set: deduped photos in a real bucket. Optionally
    # exclude photos that already have ALL configured scores populated.
    eligible_sql = """
        SELECT id, path FROM photos
        WHERE bucket IN ('instagram', 'wallpaper')
          AND dedup_status = 'unique'
        ORDER BY id
    """
    rows = conn.execute(eligible_sql).fetchall()
    if not rows:
        console.print("[yellow]No eligible photos. Run filter + dedup first.[/yellow]")
        conn.close()
        return

    console.print("  candidates: [bold]{}[/bold]".format(len(rows)))

    # Build per-model weight map from the typed Config.
    weights_by_model = {}
    for model in cfg.scoring.models:
        field = MODEL_TO_WEIGHT_FIELD[model]
        weights_by_model[model] = getattr(cfg.scoring.weights, field, 0.0)

    # Load metrics once. This downloads weights from HuggingFace on first use
    # (~100-200 MB per model) and caches them locally for subsequent runs.
    console.print("  loading models (first run downloads weights, ~minutes)...")
    metrics = {}
    for model in cfg.scoring.models:
        metrics[model] = pyiqa.create_metric(model, device=resolved_device, as_loss=False)
        console.print("    [green]ok[/green] {}".format(model))

    # Run each model independently. This means three full passes over the
    # candidate set, but it lets us write progress per model and keeps memory
    # bounded (we don't hold all metrics in memory simultaneously beyond the
    # initial load).
    for model in cfg.scoring.models:
        col = MODEL_TO_COLUMN[model]

        if resume:
            todo = conn.execute(
                "SELECT id, path FROM photos "
                "WHERE bucket IN ('instagram','wallpaper') AND dedup_status = 'unique' "
                "AND ({col} IS NULL) ORDER BY id".format(col=col)
            ).fetchall()
        else:
            todo = rows

        if not todo:
            console.print("  [dim]{}: already scored[/dim]".format(model))
            continue

        console.print("  scoring [bold]{}[/bold] on {} photos".format(model, len(todo)))
        metric = metrics[model]

        updates = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("/"),
            TimeElapsedColumn(),
            TextColumn("/"),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(model, total=len(todo))
            for r in todo:
                try:
                    raw = float(metric(r["path"]).item())
                    updates.append((raw, r["id"]))
                except Exception as e:
                    progress.console.print(
                        "    [red]ERR[/red] id={} ({}): {}".format(r["id"], r["path"], e)
                    )
                # Flush every 50 to bound memory and make resume granular.
                if len(updates) >= 50:
                    _flush_scores(conn, col, updates)
                    updates.clear()
                progress.advance(task)
        if updates:
            _flush_scores(conn, col, updates)

    # Compute composite for every candidate that has at least one score.
    console.print("  computing composite scores...")
    rows_to_compose = conn.execute(
        "SELECT id, score_nima_aesthetic, score_nima_technical, score_musiq, score_clipiqa "
        "FROM photos "
        "WHERE bucket IN ('instagram','wallpaper') AND dedup_status = 'unique'"
    ).fetchall()

    now = datetime.now().isoformat(timespec="seconds")
    composite_updates = []
    for r in rows_to_compose:
        scores = {
            "nima":           r["score_nima_aesthetic"],
            "musiq":          r["score_musiq"],
            "clipiqa":        r["score_clipiqa"],
        }
        # If any model has NULL across the board, composite stays None.
        if all(v is None for v in scores.values()):
            continue
        comp = compute_composite(scores, weights_by_model)
        composite_updates.append((comp, now, r["id"]))

    with db_mod.transaction(conn):
        conn.executemany(
            "UPDATE photos SET score_composite = ?, scored_at = ? WHERE id = ?",
            composite_updates,
        )

    # Summary
    counts = conn.execute("""
        SELECT
            COUNT(*) FILTER (WHERE score_composite IS NOT NULL) AS scored,
            COUNT(*) FILTER (WHERE score_composite IS NULL)     AS unscored
        FROM photos
        WHERE bucket IN ('instagram','wallpaper') AND dedup_status = 'unique'
    """).fetchone()
    console.print(
        "[bold]Result:[/bold] [green]{}[/green] scored, [dim]{}[/dim] without scores".format(
            counts["scored"], counts["unscored"]
        )
    )
    conn.close()


# --------------------------------------------------------------------------- #
# Internals                                                                   #
# --------------------------------------------------------------------------- #

def _flush_scores(conn, column, updates):
    """Write a batch of (raw_score, photo_id) tuples into the given column."""
    sql = "UPDATE photos SET {col} = ? WHERE id = ?".format(col=column)
    with db_mod.transaction(conn):
        conn.executemany(sql, updates)
