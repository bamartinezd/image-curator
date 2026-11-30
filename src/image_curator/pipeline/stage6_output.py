"""Stage 6 - Materialize the curated set.

For each bucket, takes the rows where rank_in_bucket <= top_n and:

  1. Copies the original file to {output}/{bucket}/{rank:03d}_{filename}.
     - Source folder is read-only (security contract): we use shutil.copy2,
       never rename/move.
     - The 3-digit zero-padded rank prefix preserves the curator's ordering
       when the user opens the folder in any file explorer.
  2. Sets selected=1 and output_path on those rows in the DB.
  3. Generates a JPEG thumbnail (long side <= 400 px) per selected photo
     under {reports}/thumbnails/{photo_id}.jpg, applying EXIF orientation.
  4. Emits a self-contained HTML report at {reports}/curation_report.html
     showing both buckets side-by-side with thumbnails, composite scores,
     EXIF excerpts and bucket reasons - so the user can do the final
     human pass before publishing.

Idempotent: running twice produces the same outputs. Before copying, each
bucket subdirectory under `output_root` is wiped of prior image files
(matching cfg.paths.extensions) so old top-N selections don't mix with the
new ones — safe_copy never overwrites, so without this they'd accumulate.
Refuses to clean any directory that overlaps cfg.paths.source: the source
folder contract ("never modified") is enforced independently of any
misconfiguration of cfg.paths.output.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from image_curator.core import db as db_mod
from image_curator.core import io as io_mod

if TYPE_CHECKING:
    from image_curator.core.config import Config


THUMBNAIL_LONG_SIDE = 400  # pixels


# --------------------------------------------------------------------------- #
# Pure helpers - testable without PIL or DB                                   #
# --------------------------------------------------------------------------- #

def format_output_filename(rank, original_name):
    """Build the destination filename for a selected photo.

    Format: '{rank:03d}_{original}' so the curator's ordering shows up when
    sorting alphabetically in the OS file picker.
    """
    if rank is None:
        raise ValueError("rank must be a positive integer")
    return "{:03d}_{}".format(int(rank), original_name)


def select_top_per_bucket(rows, top_n):
    """Filter and group rows by bucket, keeping only rank_in_bucket <= top_n.

    Returns dict bucket -> list of rows ordered by rank ascending.
    """
    by_bucket = {}
    for r in rows:
        rank = r.get("rank_in_bucket") if hasattr(r, "get") else r["rank_in_bucket"]
        if rank is None or rank > top_n:
            continue
        bucket = r["bucket"]
        by_bucket.setdefault(bucket, []).append(r)
    for bucket in by_bucket:
        by_bucket[bucket].sort(key=lambda r: r["rank_in_bucket"])
    return by_bucket


def safe_html(value):
    """HTML-escape a value, tolerant of None and non-strings."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def format_exif_summary(row):
    """Build a short, human-readable EXIF line for the report."""
    parts = []
    if row.get("camera_make") or row.get("camera_model"):
        parts.append(" ".join(filter(None, [row.get("camera_make"), row.get("camera_model")])))
    if row.get("lens"):
        parts.append(row["lens"])
    if row.get("focal_length"):
        parts.append("{}mm".format(int(row["focal_length"])))
    if row.get("aperture"):
        parts.append("f/{}".format(row["aperture"]))
    if row.get("shutter_speed"):
        ss = row["shutter_speed"]
        parts.append("1/{}s".format(int(round(1 / ss))) if ss < 1 and ss > 0 else "{}s".format(ss))
    if row.get("iso"):
        parts.append("ISO {}".format(row["iso"]))
    if row.get("date_taken"):
        # Just the date portion is enough for the report
        parts.append(str(row["date_taken"])[:10])
    return " · ".join(parts) if parts else "no EXIF"


# --------------------------------------------------------------------------- #
# Orchestrator                                                                #
# --------------------------------------------------------------------------- #

def run(cfg, *, top=None):
    """Copy outputs and generate the report."""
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
    console.print("[bold]Stage 6 - Output[/bold]")

    top_n = int(top) if top is not None else cfg.ranking.top_n
    output_root = Path(cfg.paths.output)
    reports_root = Path(cfg.paths.reports)
    output_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)
    thumbs_dir = reports_root / "thumbnails"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    conn = db_mod.connect(cfg.paths.database)

    # Reset selection state - photos that previously qualified but no longer
    # do (e.g., after re-ranking) need to lose their selected=1 flag.
    conn.execute("UPDATE photos SET selected = 0, output_path = NULL")
    conn.commit()

    rows = conn.execute("""
        SELECT id, path, filename, bucket, rank_in_bucket, score_composite,
               width, height, camera_make, camera_model, lens, iso,
               aperture, shutter_speed, focal_length, date_taken,
               num_faces, max_face_area, bucket_reasons,
               score_nima_aesthetic, score_musiq, score_clipiqa
        FROM photos
        WHERE bucket IN ('instagram','wallpaper')
          AND dedup_status = 'unique'
          AND is_burst_winner = 1
          AND rank_in_bucket IS NOT NULL
          AND rank_in_bucket <= ?
        ORDER BY bucket, rank_in_bucket
    """, (top_n,)).fetchall()

    selected = select_top_per_bucket([dict(r) for r in rows], top_n)
    total = sum(len(v) for v in selected.values())

    if total == 0:
        console.print("[yellow]No photos to output. Run earlier stages first.[/yellow]")
        conn.close()
        return

    counts = {b: len(v) for b, v in selected.items()}
    console.print("  selected: " + ", ".join("{}={}".format(b, n) for b, n in counts.items()))

    # Clean stale outputs in every configured bucket directory — even ones
    # with zero current selections, so the output folder always reflects the
    # current curation state. The guardrail in _clean_bucket_dir refuses to
    # touch anything that overlaps cfg.paths.source.
    for bucket in cfg.buckets:
        bucket_dir = output_root / bucket
        if not bucket_dir.exists():
            continue
        removed = _clean_bucket_dir(bucket_dir, cfg.paths.source, cfg.paths.extensions)
        if removed:
            console.print(
                "  cleaned [dim]{}/[/dim]: removed {} prior file(s)".format(bucket, removed)
            )

    output_updates = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("/"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("output", total=total)

        for bucket, bucket_rows in selected.items():
            bucket_dir = output_root / bucket
            bucket_dir.mkdir(parents=True, exist_ok=True)

            for r in bucket_rows:
                src = Path(r["path"])
                rank = r["rank_in_bucket"]
                new_name = format_output_filename(rank, r["filename"])

                try:
                    dst = io_mod.safe_copy(src, bucket_dir, new_name=new_name)
                    output_updates.append((str(dst), r["id"]))
                except Exception as e:
                    progress.console.print(
                        "  [red]ERR copy[/red] id={} ({}): {}".format(r["id"], src, e)
                    )

                # Thumbnail (regenerate only if missing).
                thumb_path = thumbs_dir / "{}.jpg".format(r["id"])
                if not thumb_path.exists():
                    try:
                        _make_thumbnail(src, thumb_path, THUMBNAIL_LONG_SIDE)
                    except Exception as e:
                        progress.console.print(
                            "  [red]ERR thumb[/red] id={} ({}): {}".format(r["id"], src, e)
                        )

                progress.advance(task)

    if output_updates:
        with db_mod.transaction(conn):
            conn.executemany(
                "UPDATE photos SET selected = 1, output_path = ? WHERE id = ?",
                output_updates,
            )

    # Generate the HTML report.
    report_path = reports_root / "curation_report.html"
    _write_html_report(report_path, selected, thumbs_dir, cfg, top_n)

    console.print("[bold]Result:[/bold]")
    console.print("  output:   [cyan]{}[/cyan]".format(output_root))
    console.print("  thumbs:   [cyan]{}[/cyan]".format(thumbs_dir))
    console.print("  report:   [cyan]{}[/cyan]".format(report_path))

    conn.close()


# --------------------------------------------------------------------------- #
# Internals                                                                   #
# --------------------------------------------------------------------------- #

def _paths_overlap(a, b):
    """True if either path is at or under the other, after resolving symlinks.

    Used as a safety check before any destructive operation: we never want to
    delete a file in a directory that turns out to be the source tree (or has
    the source tree nested inside it).
    """
    a = Path(a).resolve()
    b = Path(b).resolve()
    for x, y in ((a, b), (b, a)):
        try:
            x.relative_to(y)
            return True
        except ValueError:
            continue
    return False


def _clean_bucket_dir(bucket_dir, source_root, extensions):
    """Remove top-level image files from bucket_dir. Returns count removed.

    Skips subdirectories and non-image files (anything not matching one of
    `extensions`). Raises RuntimeError if bucket_dir overlaps source_root
    in either direction — this is the last line of defense for the "source
    folder is read-only" contract.
    """
    bucket_dir = Path(bucket_dir)
    if _paths_overlap(bucket_dir, source_root):
        raise RuntimeError(
            "Refusing to clean {}: overlaps with source folder {}".format(
                bucket_dir, source_root
            )
        )

    if not bucket_dir.exists():
        return 0

    ext_set = {e.lower() if e.startswith(".") else "." + e.lower() for e in extensions}
    removed = 0
    for entry in bucket_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in ext_set:
            entry.unlink()
            removed += 1
    return removed


def _make_thumbnail(src, dst, long_side):
    """Create a JPEG thumbnail with the long side at most `long_side` pixels."""
    from PIL import Image, ImageOps

    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((long_side, long_side), Image.LANCZOS)
        img.save(dst, "JPEG", quality=85, optimize=True)


def _write_html_report(report_path, selected_by_bucket, thumbs_dir, cfg, top_n):
    """Render the curation report as a self-contained HTML file."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    counts = {b: len(v) for b, v in selected_by_bucket.items()}

    sections_html = []
    for bucket in ("wallpaper", "instagram"):
        rows = selected_by_bucket.get(bucket, [])
        if not rows:
            continue
        cards = []
        for r in rows:
            try:
                reasons = json.loads(r["bucket_reasons"]) if r.get("bucket_reasons") else []
            except (TypeError, ValueError):
                reasons = []
            reasons_html = "".join("<li>{}</li>".format(safe_html(rs)) for rs in reasons)
            score = r.get("score_composite")
            score_str = "{:.3f}".format(score) if score is not None else "—"
            faces_str = "{} face{}".format(
                r.get("num_faces") or 0,
                "s" if (r.get("num_faces") or 0) != 1 else "",
            )
            mfa = r.get("max_face_area")
            if mfa is not None:
                faces_str += " (largest: {:.1%})".format(mfa)
            exif = format_exif_summary(r)
            cards.append(_card_html(r, score_str, faces_str, exif, reasons_html))
        section_title = "{} ({})".format(bucket.upper(), len(rows))
        sections_html.append(
            '<section class="bucket"><h2>{}</h2><div class="grid">{}</div></section>'.format(
                safe_html(section_title), "".join(cards),
            )
        )

    body = "".join(sections_html) or "<p>No selections.</p>"
    document = _HTML_TEMPLATE.format(
        generated_at=safe_html(generated_at),
        top_n=top_n,
        wallpaper_count=counts.get("wallpaper", 0),
        instagram_count=counts.get("instagram", 0),
        body=body,
        source=safe_html(cfg.paths.source),
        output=safe_html(cfg.paths.output),
    )
    report_path.write_text(document, encoding="utf-8")


def _card_html(r, score_str, faces_str, exif, reasons_html):
    """Render one photo card (thumbnail + metadata)."""
    pid = r["id"]
    rank = r.get("rank_in_bucket")
    filename = r.get("filename") or ""
    full_path = r.get("path") or ""
    width = r.get("width") or 0
    height = r.get("height") or 0
    nima = r.get("score_nima_aesthetic")
    musiq = r.get("score_musiq")
    clipiqa = r.get("score_clipiqa")

    score_breakdown = []
    if nima is not None:    score_breakdown.append("NIMA {:.2f}".format(nima))
    if musiq is not None:   score_breakdown.append("MUSIQ {:.1f}".format(musiq))
    if clipiqa is not None: score_breakdown.append("CLIP-IQA {:.3f}".format(clipiqa))

    return (
        '<article class="card">'
        '<a href="file:///{path_url}" target="_blank" rel="noopener">'
        '<img src="thumbnails/{pid}.jpg" alt="{filename}" loading="lazy" /></a>'
        '<div class="meta">'
          '<div class="rank">#{rank:03d}</div>'
          '<div class="filename">{filename}</div>'
          '<div class="score"><strong>{score_str}</strong> '
          '<span class="dim">({breakdown})</span></div>'
          '<div class="dim">{w}×{h} · {faces}</div>'
          '<div class="dim">{exif}</div>'
          '<details><summary>bucket reasons</summary><ul>{reasons}</ul></details>'
        '</div></article>'
    ).format(
        pid=pid,
        rank=rank,
        path_url=safe_html(full_path).replace("\\", "/"),
        filename=safe_html(filename),
        score_str=safe_html(score_str),
        breakdown=safe_html(" · ".join(score_breakdown) or "—"),
        w=width, h=height,
        faces=safe_html(faces_str),
        exif=safe_html(exif),
        reasons=reasons_html or "<li>(none)</li>",
    )


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>image-curator report</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         margin: 0; padding: 24px; background: #fafafa; color: #111; }}
  @media (prefers-color-scheme: dark) {{
    body {{ background: #111; color: #eee; }}
    .card {{ background: #1c1c1c; }}
    .dim {{ color: #888; }}
  }}
  h1 {{ margin-top: 0; }}
  header.summary {{ padding: 16px; border-radius: 8px;
                    background: rgba(0,0,0,0.04); margin-bottom: 24px; }}
  @media (prefers-color-scheme: dark) {{ header.summary {{ background: rgba(255,255,255,0.05); }} }}
  .bucket {{ margin-bottom: 48px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
           gap: 16px; }}
  .card {{ background: #fff; border-radius: 8px; overflow: hidden;
           box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .card img {{ display: block; width: 100%; height: auto; }}
  .meta {{ padding: 12px; font-size: 13px; line-height: 1.5; }}
  .rank {{ font-weight: 600; font-size: 16px; }}
  .filename {{ font-family: ui-monospace, monospace; font-size: 12px;
               color: #555; word-break: break-all; }}
  @media (prefers-color-scheme: dark) {{ .filename {{ color: #aaa; }} }}
  .score {{ margin: 4px 0; }}
  .dim {{ color: #777; font-size: 12px; }}
  details {{ margin-top: 8px; }}
  summary {{ cursor: pointer; color: #777; font-size: 12px; }}
  details ul {{ margin: 4px 0 0 16px; padding: 0; font-size: 11px; color: #888; }}
</style>
</head>
<body>
<header class="summary">
  <h1>image-curator report</h1>
  <div class="dim">Generated {generated_at} · top {top_n} per bucket</div>
  <div class="dim">source: {source}</div>
  <div class="dim">output: {output}</div>
  <p>Wallpaper: <strong>{wallpaper_count}</strong> · Instagram: <strong>{instagram_count}</strong></p>
</header>
{body}
</body>
</html>
"""
