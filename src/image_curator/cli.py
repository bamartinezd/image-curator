"""Command-line entrypoint: `curator <subcommand>`.

Subcommands map 1:1 to pipeline stages. `run-all` chains them in order.
Each command is resume-safe: re-running picks up from where the DB left off.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from image_curator import __version__
from image_curator.core import config as config_mod
from image_curator.core import db as db_mod

app = typer.Typer(
    name="curator",
    help="Local GPU-accelerated photo curation pipeline.",
    no_args_is_help=True,
    add_completion=False,
)
tools_app = typer.Typer(help="Standalone utilities (independent of the pipeline).")
app.add_typer(tools_app, name="tools")

console = Console()


def _load_config(config_path: Optional[Path]) -> config_mod.Config:
    return config_mod.load(config_path)


# --------------------------------------------------------------------------- #
# Top-level commands                                                          #
# --------------------------------------------------------------------------- #

@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(f"image-curator [bold]{__version__}[/bold]")


@app.command()
def status(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.toml"),
) -> None:
    """Show pipeline progress: how many photos have completed each stage."""
    cfg = _load_config(config)
    conn = db_mod.connect(cfg.paths.database)
    progress = db_mod.stage_progress(conn)
    conn.close()

    total = progress["total"] or 1
    table = Table(title=f"Pipeline status — {cfg.paths.database}")
    table.add_column("Stage", style="cyan")
    table.add_column("Done", justify="right", style="green")
    table.add_column("of", justify="right")
    table.add_column("%", justify="right", style="yellow")

    for stage in ("indexed", "filtered", "deduped", "scored", "ranked", "selected"):
        n = progress[stage]
        pct = (n / total) * 100 if stage != "selected" else (n / total) * 100
        table.add_row(stage, str(n), str(progress["total"]), f"{pct:5.1f}")
    console.print(table)


# --------------------------------------------------------------------------- #
# Pipeline stages                                                             #
# --------------------------------------------------------------------------- #

@app.command()
def index(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    force: bool = typer.Option(False, "--force", help="Re-index even if up to date."),
) -> None:
    """Stage 1 — walk source folder, extract dimensions/EXIF/hashes."""
    from image_curator.pipeline import stage1_index
    cfg = _load_config(config)
    stage1_index.run(cfg, force=force)


@app.command(name="filter")
def filter_cmd(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Stage 2 — assign each photo to a bucket (instagram | wallpaper | reject)."""
    from image_curator.pipeline import stage2_filter
    cfg = _load_config(config)
    stage2_filter.run(cfg)


@app.command()
def dedup(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Stage 3 — exact + perceptual deduplication and burst clustering."""
    from image_curator.pipeline import stage3_dedup
    cfg = _load_config(config)
    stage3_dedup.run(cfg)


@app.command()
def score(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    device: Optional[str] = typer.Option(None, "--device", help="cuda | cpu | auto"),
    resume: bool = typer.Option(True, "--resume/--restart"),
) -> None:
    """Stage 4 — run NIMA / MUSIQ / CLIP-IQA on every filtered photo."""
    from image_curator.pipeline import stage4_score
    cfg = _load_config(config)
    stage4_score.run(cfg, device=device, resume=resume)


@app.command()
def rank(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Stage 5 — apply bucket-aware rules (faces, composition) and rank."""
    from image_curator.pipeline import stage5_rank
    cfg = _load_config(config)
    stage5_rank.run(cfg)


@app.command()
def output(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    top: Optional[int] = typer.Option(None, "--top", help="Override top_n from config."),
) -> None:
    """Stage 6 — copy top N per bucket to output folder + HTML report."""
    from image_curator.pipeline import stage6_output
    cfg = _load_config(config)
    stage6_output.run(cfg, top=top)


@app.command(name="run-all")
def run_all(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    top: Optional[int] = typer.Option(None, "--top"),
    device: Optional[str] = typer.Option(None, "--device", help="cuda | cpu | auto"),
) -> None:
    """Run every stage in order. Resume-safe."""
    from image_curator.pipeline import (
        stage1_index, stage2_filter, stage3_dedup,
        stage4_score, stage5_rank, stage6_output,
    )
    cfg = _load_config(config)
    console.print("[bold]Running full pipeline...[/bold]")
    stage1_index.run(cfg)
    stage2_filter.run(cfg)
    stage3_dedup.run(cfg)
    stage4_score.run(cfg, device=device, resume=True)
    stage5_rank.run(cfg)
    stage6_output.run(cfg, top=top)
    console.print("[bold green]Pipeline complete.[/bold green]")


# --------------------------------------------------------------------------- #
# Standalone tools                                                            #
# --------------------------------------------------------------------------- #

@tools_app.command("dedup-exact")
def tools_dedup_exact() -> None:
    """SHA-256-based deduplication in-place (port of dedup-in-place.js)."""
    console.print("[yellow]Tool stub — Phase 2.[/yellow]")
    raise typer.Exit(code=2)


@tools_app.command("dedup-perceptual")
def tools_dedup_perceptual() -> None:
    """Perceptual / burst deduplication (port of dedup-bursts.js)."""
    console.print("[yellow]Tool stub — Phase 2.[/yellow]")
    raise typer.Exit(code=2)


@tools_app.command("verify-dupes")
def tools_verify_dupes() -> None:
    """Verify Duplicates folder is fully covered by Base before deletion."""
    console.print("[yellow]Tool stub - Phase 2.[/yellow]")
    raise typer.Exit(code=2)


@tools_app.command("google-photos-wipe")
def tools_google_photos_wipe() -> None:
    """Browser automation to wipe Google Photos (port of delete-photos.js)."""
    console.print("[yellow]Tool stub - Phase 5.[/yellow]")
    raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
