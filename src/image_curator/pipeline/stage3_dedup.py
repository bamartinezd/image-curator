"""Stage 3 — Deduplication and burst detection.

Three passes over the photos that survived stage 2:

  1. Exact dedup  → group by sha256. First-seen wins ('unique'); rest get
                    'exact_dup_of:<id>'.
  2. Perceptual   → among 'unique' photos, find any pair with phash Hamming
                    distance ≤ cfg.dedup.phash_max_distance. Loser gets
                    'perceptual_dup_of:<id>'.
  3. Bursts       → among the remaining 'unique' photos, group consecutive
                    timestamps within cfg.dedup.burst_max_seconds and small
                    perceptual distance. Each member gets the same burst_id.

Stage 5 picks the burst winner (highest composite score). Until then, every
burst member is `dedup_status='unique'` and has a shared `burst_id`.

Numpy is used to vectorize the perceptual dedup pass: 8000 photos with
64-bit hashes is 32M comparisons, which runs in ~3 seconds via XOR + popcount
on uint64 arrays. The cleaner BK-tree approach is overkill at this scale.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from image_curator.core import db as db_mod

if TYPE_CHECKING:
    from image_curator.core.config import Config


def run(cfg: "Config") -> None:
    from rich.console import Console
    console = Console()

    conn = db_mod.connect(cfg.paths.database)

    # Reset previous dedup state so re-runs are deterministic.
    conn.execute("""
        UPDATE photos SET
            dedup_status = NULL,
            burst_id = NULL,
            is_burst_winner = 0,
            deduped_at = NULL
        WHERE bucket IN ('instagram', 'wallpaper')
    """)
    conn.commit()

    console.print("[bold]Stage 3 — Dedup[/bold]")
    n_total = conn.execute(
        "SELECT COUNT(*) FROM photos WHERE bucket IN ('instagram','wallpaper')"
    ).fetchone()[0]
    console.print(f"  candidates: {n_total}")

    if n_total == 0:
        conn.close()
        console.print("[yellow]No filtered photos to dedup. Run `curator filter` first.[/yellow]")
        return

    # ---------- 1. Exact dedup --------------------------------------------- #
    console.print("  pass 1: exact (SHA-256)...")
    n_exact = _exact_dedup(conn)
    console.print(f"    [green]{n_exact}[/green] exact duplicates marked")

    # ---------- 2. Perceptual dedup ---------------------------------------- #
    console.print("  pass 2: perceptual (pHash Hamming ≤ "
                  f"{cfg.dedup.phash_max_distance})...")
    n_perc = _perceptual_dedup(conn, cfg.dedup.phash_max_distance)
    console.print(f"    [green]{n_perc}[/green] perceptual duplicates marked")

    # ---------- 3. Burst clustering ---------------------------------------- #
    console.print(f"  pass 3: bursts (Δt ≤ {cfg.dedup.burst_max_seconds}s)...")
    n_bursts, n_burst_members = _cluster_bursts(
        conn,
        max_seconds=cfg.dedup.burst_max_seconds,
        phash_threshold=max(2, cfg.dedup.phash_max_distance // 2),
    )
    console.print(
        f"    [green]{n_bursts}[/green] bursts found, "
        f"[green]{n_burst_members}[/green] photos in bursts"
    )

    # Stamp deduped_at for everything we processed.
    conn.execute("""
        UPDATE photos SET deduped_at = ?
        WHERE bucket IN ('instagram','wallpaper')
    """, (datetime.now().isoformat(timespec="seconds"),))
    conn.commit()

    # Final counts for summary.
    counts = conn.execute("""
        SELECT
            SUM(CASE WHEN dedup_status = 'unique' THEN 1 ELSE 0 END) AS unique_n,
            SUM(CASE WHEN dedup_status LIKE 'exact_dup_of:%' THEN 1 ELSE 0 END) AS exact_n,
            SUM(CASE WHEN dedup_status LIKE 'perceptual_dup_of:%' THEN 1 ELSE 0 END) AS perc_n
        FROM photos WHERE bucket IN ('instagram','wallpaper')
    """).fetchone()

    console.print(
        f"[bold]Result:[/bold] "
        f"unique={counts['unique_n']}, "
        f"exact_dup={counts['exact_n']}, "
        f"perc_dup={counts['perc_n']}"
    )
    conn.close()


# --------------------------------------------------------------------------- #
# Pass 1 — Exact                                                              #
# --------------------------------------------------------------------------- #

def _exact_dedup(conn) -> int:  # noqa: D401
    """Mark exact byte-identical duplicates. First seen (lowest id) wins."""
    rows = conn.execute("""
        SELECT id, sha256 FROM photos
        WHERE bucket IN ('instagram','wallpaper')
        ORDER BY id ASC
    """).fetchall()

    seen: dict[str, int] = {}
    updates: list[tuple[str, int]] = []

    for r in rows:
        sha = r["sha256"]
        if not sha:
            updates.append(("unique", r["id"]))
            continue
        if sha in seen:
            updates.append((f"exact_dup_of:{seen[sha]}", r["id"]))
        else:
            seen[sha] = r["id"]
            updates.append(("unique", r["id"]))

    with db_mod.transaction(conn):
        conn.executemany(
            "UPDATE photos SET dedup_status = ? WHERE id = ?",
            updates,
        )

    return sum(1 for s, _ in updates if s.startswith("exact_dup_of"))


# --------------------------------------------------------------------------- #
# Pass 2 — Perceptual                                                          #
# --------------------------------------------------------------------------- #

def _perceptual_dedup(conn, max_distance: int) -> int:
    """Mark perceptual near-duplicates among the 'unique' set.

    O(n²) with vectorized popcount on uint64 arrays. For n ≈ 10k this is fast
    enough that the simpler algorithm beats a BK-tree in practice.
    """
    import numpy as np  # local — only needed when actually deduping

    rows = conn.execute("""
        SELECT id, phash FROM photos
        WHERE bucket IN ('instagram','wallpaper')
          AND dedup_status = 'unique'
          AND phash IS NOT NULL
        ORDER BY id ASC
    """).fetchall()

    if len(rows) < 2:
        return 0

    ids = np.array([r["id"] for r in rows], dtype=np.int64)
    hashes = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)

    # For each photo (in id order), find the lowest-id earlier photo within
    # `max_distance`. If found, mark current as perceptual_dup_of:that.
    updates: list[tuple[str, int]] = []

    for i in range(1, len(hashes)):
        # Hamming distances against all earlier photos.
        x = np.bitwise_xor(hashes[:i], hashes[i])
        # popcount on uint64: cast each value through bin-counting via numpy.
        # np.unpackbits requires bytes, so reinterpret.
        dists = _popcount_u64(x)
        # Earliest match wins (deterministic, oldest survives).
        match_idx = np.argmax(dists <= max_distance)  # first True
        if dists[match_idx] <= max_distance:
            survivor = int(ids[match_idx])
            current = int(ids[i])
            if survivor != current:
                updates.append((f"perceptual_dup_of:{survivor}", current))

    if updates:
        with db_mod.transaction(conn):
            conn.executemany(
                "UPDATE photos SET dedup_status = ? WHERE id = ?",
                updates,
            )

    return len(updates)


def _popcount_u64(arr):
    """Vectorized population count on a uint64 numpy array.

    np.unpackbits expects uint8 input; we view-cast then sum 8 bits per byte.
    """
    import numpy as np
    bytes_view = arr.view(np.uint8).reshape(-1, 8)
    return np.unpackbits(bytes_view, axis=1).sum(axis=1)


# --------------------------------------------------------------------------- #
# Pass 3 — Bursts                                                              #
# --------------------------------------------------------------------------- #

def _cluster_bursts(conn, *, max_seconds: int, phash_threshold: int) -> tuple[int, int]:
    """Group consecutive shots of the same scene.

    A photo is part of a burst with the previous one iff:
      (a) both have date_taken
      (b) Δt ≤ max_seconds
      (c) phash Hamming distance ≤ phash_threshold

    Returns (n_bursts, n_burst_members).
    """
    rows = conn.execute("""
        SELECT id, phash, date_taken FROM photos
        WHERE bucket IN ('instagram','wallpaper')
          AND dedup_status = 'unique'
          AND date_taken IS NOT NULL
        ORDER BY date_taken ASC, id ASC
    """).fetchall()

    if len(rows) < 2:
        return (0, 0)

    burst_ids: dict[int, int] = {}     # photo_id -> burst_id
    next_burst_id = 1
    prev = None

    def parse_dt(s: str) -> datetime | None:
        try:
            return datetime.fromisoformat(s)
        except (TypeError, ValueError):
            return None

    def hamming_int(a_hex: str, b_hex: str) -> int:
        return (int(a_hex, 16) ^ int(b_hex, 16)).bit_count()

    for r in rows:
        dt = parse_dt(r["date_taken"])
        if not dt or not r["phash"]:
            prev = None
            continue

        if prev is not None:
            prev_id, prev_hash, prev_dt = prev
            within_time = (dt - prev_dt) <= timedelta(seconds=max_seconds)
            within_hash = hamming_int(prev_hash, r["phash"]) <= phash_threshold
            if within_time and within_hash:
                # Same burst as prev.
                bid = burst_ids.get(prev_id) or next_burst_id
                if prev_id not in burst_ids:
                    burst_ids[prev_id] = bid
                    next_burst_id = max(next_burst_id, bid + 1)
                burst_ids[r["id"]] = bid
                prev = (r["id"], r["phash"], dt)
                continue

        prev = (r["id"], r["phash"], dt)

    if not burst_ids:
        return (0, 0)

    with db_mod.transaction(conn):
        conn.executemany(
            "UPDATE photos SET burst_id = ? WHERE id = ?",
            [(bid, pid) for pid, bid in burst_ids.items()],
        )

    n_bursts = len(set(burst_ids.values()))
    return (n_bursts, len(burst_ids))
