"""Stage 5 - Ranking with bucket-aware rules and face detection.

Operates only on photos with `dedup_status = 'unique'` AND a composite score.

Three things happen:

  1. Face detection (mediapipe) - populate has_faces, num_faces, max_face_area.
     Resume-safe at the photo level: skipped for rows that already have it.

  2. Bucket-aware score adjustment (in-memory only, NOT persisted):
     - 'wallpaper': drop photos where max_face_area > ranking.wallpaper.max_face_area_ratio
       (a wallpaper with a prominent face is awkward).
     - 'instagram': add ranking.instagram.face_score_boost per detected face,
       capped at +0.20, since family/personal photos with faces are usually
       the ones you want to publish.

  3. Burst resolution (`is_burst_winner`): within each burst_id, only the
     highest-adjusted-score photo gets is_burst_winner=1. Singletons (NULL
     burst_id) are winners by default.

  4. Rank assignment per bucket: among burst-winners with a valid adjusted
     score, sort descending and write rank_in_bucket starting at 1.

Stage 6 then takes rank_in_bucket <= top_n per bucket and copies those.

The adjusted score is intentionally NOT persisted - stage5 is fully
re-runnable from the persisted (composite, faces) inputs, so tweaking
ranking weights in config.toml just needs `curator rank` again.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from image_curator.core import db as db_mod

if TYPE_CHECKING:
    from image_curator.core.config import Config


# Cap on the total face boost for Instagram photos. Without this, a photo
# with 5 detected faces could shoot to composite + 0.50, drowning out the
# actual aesthetic score.
INSTAGRAM_FACE_BOOST_CAP = 0.20


# --------------------------------------------------------------------------- #
# Pure ranking logic - no DB, no mediapipe, easy to test                      #
# --------------------------------------------------------------------------- #

def adjusted_score(
    *,
    composite,
    bucket,
    num_faces,
    max_face_area,
    wallpaper_max_face_area_ratio,
    instagram_face_score_boost,
):
    """Return the score used for ranking, or None if the photo is excluded.

    Rules:
      - Excluded if composite is None.
      - For 'wallpaper': excluded if max_face_area > wallpaper_max_face_area_ratio.
      - For 'instagram': add instagram_face_score_boost per face detected,
        capped at +INSTAGRAM_FACE_BOOST_CAP, then clamp final to [0, 1].
      - Other buckets: pass composite through unchanged.
    """
    if composite is None:
        return None

    if bucket == "wallpaper":
        if max_face_area is not None and max_face_area > wallpaper_max_face_area_ratio:
            return None
        return composite

    if bucket == "instagram":
        if num_faces and num_faces > 0:
            boost = min(num_faces * instagram_face_score_boost, INSTAGRAM_FACE_BOOST_CAP)
            return min(composite + boost, 1.0)
        return composite

    return composite


def resolve_bursts(rows):
    """Decide which photo wins each burst.

    Args:
      rows: iterable of dicts with keys: id, burst_id, adjusted (may be None).

    Yields (id, is_burst_winner_int) for every input row. Singletons
    (NULL burst_id) always win. Burst losers and bursts where every member
    is excluded (adjusted=None) all get is_burst_winner=0.
    """
    by_burst = {}
    out = []
    for r in rows:
        if r.get("burst_id") is None:
            # Singleton: winner by default. Even if its adjusted is None,
            # we mark it 1 so a re-rank sees a clean state; the rank phase
            # will skip it via the adjusted=None filter anyway.
            out.append((r["id"], 1))
        else:
            by_burst.setdefault(r["burst_id"], []).append(r)

    for bid, members in by_burst.items():
        scored = [m for m in members if m.get("adjusted") is not None]
        if not scored:
            for m in members:
                out.append((m["id"], 0))
            continue
        winner = max(scored, key=lambda m: m["adjusted"])
        for m in members:
            out.append((m["id"], 1 if m["id"] == winner["id"] else 0))

    return out


def assign_ranks(rows):
    """Sort eligible photos within each bucket and yield (id, rank) pairs.

    Args:
      rows: iterable of dicts with keys: id, bucket, adjusted, is_burst_winner.

    Only rows where is_burst_winner=1 AND adjusted is not None are ranked.
    Rank starts at 1 (best). Returns (id, rank) for ranked rows, plus
    (id, None) for excluded ones, so the caller can issue a single bulk update.
    """
    by_bucket = {}
    excluded = []
    for r in rows:
        if r.get("is_burst_winner") != 1 or r.get("adjusted") is None:
            excluded.append((r["id"], None))
            continue
        by_bucket.setdefault(r["bucket"], []).append(r)

    out = list(excluded)
    for bucket, group in by_bucket.items():
        group.sort(key=lambda r: -r["adjusted"])
        for rank, r in enumerate(group, start=1):
            out.append((r["id"], rank))
    return out


# --------------------------------------------------------------------------- #
# Face detection - MediaPipe Tasks                                            #
# --------------------------------------------------------------------------- #

def _create_face_detector():
    try:
        import mediapipe as mp
    except ImportError as e:
        raise RuntimeError(
            "Face detection requires mediapipe + numpy + Pillow. "
            "Install with: python -m pip install -e \".[ml]\""
        ) from e

    from image_curator.core.model_assets import get_face_model_path

    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(get_face_model_path())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
    )
    return mp.tasks.vision.FaceDetector.create_from_options(options)


def _read_face_image(path):
    try:
        import numpy as np
        from PIL import Image, ImageOps
    except ImportError as e:
        raise RuntimeError(
            "Face detection requires mediapipe + numpy + Pillow. "
            "Install with: python -m pip install -e \".[ml]\""
        ) from e

    try:
        with Image.open(path) as img:
            return np.array(ImageOps.exif_transpose(img.convert("RGB")))
    except Exception:
        return None


def _detect_faces_with_detector(image_array, detector):
    import mediapipe as mp

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_array)
    results = detector.detect(image)

    if not results or not results.detections:
        return (0, None)

    image_height, image_width = image_array.shape[:2]
    detections = [
        detection
        for detection in results.detections
        if detection.categories and float(detection.categories[0].score) >= 0.5
    ]
    if not detections:
        return (0, None)

    max_area = 0.0
    for detection in detections:
        bbox = detection.bounding_box
        width = max(0.0, min(float(image_width), float(bbox.width))) / image_width
        height = max(0.0, min(float(image_height), float(bbox.height))) / image_height
        max_area = max(max_area, width * height)

    return (len(detections), max_area if max_area > 0 else None)


def detect_faces(path):
    """Run full-range MediaPipe Tasks face detection on one image.

    Returns (num_faces, max_face_area_ratio) where:
      - num_faces is the count of detections with confidence >= 0.5
      - max_face_area_ratio is max(face_w * face_h / image_w / image_h),
        a value in [0, 1] indicating how much of the frame the largest face
        occupies. None if no faces detected.

    Image decoding errors return (0, None). Model setup and inference errors
    are surfaced rather than recorded as photos without faces.
    """
    image_array = _read_face_image(path)
    if image_array is None:
        return (0, None)

    with _create_face_detector() as detector:
        return _detect_faces_with_detector(image_array, detector)


# --------------------------------------------------------------------------- #
# Orchestrator                                                                #
# --------------------------------------------------------------------------- #

def run(cfg):
    """Detect faces, adjust scores, resolve bursts, and rank within each bucket."""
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
    console.print("[bold]Stage 5 - Rank[/bold]")

    conn = db_mod.connect(cfg.paths.database)

    # Resolve and initialize the detector before mutating rank state. Model
    # setup failures must not be recorded as photos without faces.
    todo_faces = conn.execute("""
        SELECT id, path FROM photos
        WHERE bucket IN ('instagram', 'wallpaper')
          AND dedup_status = 'unique'
          AND has_faces IS 0
          AND num_faces IS 0
          AND max_face_area IS NULL
        ORDER BY id
    """).fetchall()
    face_detector = None
    if todo_faces:
        try:
            face_detector = _create_face_detector()
        except Exception:
            conn.close()
            raise

    # Step 0: clear prior rank state so re-runs are deterministic. Face
    # detection results are kept (expensive to recompute and don't depend
    # on ranking thresholds).
    conn.execute("""
        UPDATE photos SET
            is_burst_winner = 0,
            rank_in_bucket  = NULL,
            ranked_at       = NULL
        WHERE bucket IN ('instagram', 'wallpaper') AND dedup_status = 'unique'
    """)
    conn.commit()

    if todo_faces:
        console.print("  detecting faces in [bold]{}[/bold] photos...".format(len(todo_faces)))
        face_updates = []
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
            task = progress.add_task("faces", total=len(todo_faces))
            assert face_detector is not None
            with face_detector as detector:
                for r in todo_faces:
                    image_array = _read_face_image(r["path"])
                    if image_array is None:
                        n, max_area = 0, None
                    else:
                        n, max_area = _detect_faces_with_detector(image_array, detector)
                    face_updates.append((1 if n > 0 else 0, n, max_area, r["id"]))
                    if len(face_updates) >= 50:
                        _flush_faces(conn, face_updates)
                        face_updates.clear()
                    progress.advance(task)
        if face_updates:
            _flush_faces(conn, face_updates)
    else:
        console.print("  [dim]face detection: already done[/dim]")

    # Step 2: load all rankable rows + current state.
    rows = conn.execute("""
        SELECT id, bucket, burst_id, score_composite, num_faces, max_face_area
        FROM photos
        WHERE bucket IN ('instagram', 'wallpaper')
          AND dedup_status = 'unique'
        ORDER BY id
    """).fetchall()

    if not rows:
        console.print("[yellow]No ranked candidates. Run filter + dedup + score first.[/yellow]")
        conn.close()
        return

    # Step 3: compute adjusted score per row (in memory).
    enriched = []
    for r in rows:
        adj = adjusted_score(
            composite=r["score_composite"],
            bucket=r["bucket"],
            num_faces=r["num_faces"],
            max_face_area=r["max_face_area"],
            wallpaper_max_face_area_ratio=cfg.ranking.wallpaper_max_face_area_ratio,
            instagram_face_score_boost=cfg.ranking.instagram_face_score_boost,
        )
        enriched.append({
            "id": r["id"],
            "bucket": r["bucket"],
            "burst_id": r["burst_id"],
            "adjusted": adj,
        })

    # Step 4: resolve bursts -> is_burst_winner
    burst_results = resolve_bursts(enriched)
    burst_map = dict(burst_results)
    for e in enriched:
        e["is_burst_winner"] = burst_map.get(e["id"], 0)

    with db_mod.transaction(conn):
        conn.executemany(
            "UPDATE photos SET is_burst_winner = ? WHERE id = ?",
            [(burst_map[i], i) for i in burst_map],
        )

    # Step 5: assign ranks within each bucket
    rank_results = assign_ranks(enriched)
    now = datetime.now().isoformat(timespec="seconds")

    with db_mod.transaction(conn):
        conn.executemany(
            "UPDATE photos SET rank_in_bucket = ?, ranked_at = ? WHERE id = ?",
            [(rank, now, pid) for pid, rank in rank_results],
        )

    # Summary
    summary = conn.execute("""
        SELECT bucket,
               COUNT(*) FILTER (WHERE rank_in_bucket IS NOT NULL) AS ranked,
               COUNT(*) FILTER (WHERE is_burst_winner = 1)        AS winners
        FROM photos
        WHERE bucket IN ('instagram','wallpaper') AND dedup_status = 'unique'
        GROUP BY bucket
    """).fetchall()

    parts = []
    for s in summary:
        parts.append("{}: {} ranked, {} burst winners".format(
            s["bucket"], s["ranked"], s["winners"]
        ))
    console.print("[bold]Result:[/bold] " + ", ".join(parts) if parts else "[yellow]No ranks computed[/yellow]")

    conn.close()


# --------------------------------------------------------------------------- #
# Internals                                                                   #
# --------------------------------------------------------------------------- #

def _flush_faces(conn, updates):
    with db_mod.transaction(conn):
        conn.executemany(
            "UPDATE photos SET has_faces = ?, num_faces = ?, max_face_area = ? WHERE id = ?",
            updates,
        )
