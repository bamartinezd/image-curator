"""Safe filesystem operations.

The pipeline never writes to the source folder. Every helper here that takes
a source path is read-only on that path. Outputs go to a separate folder.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterator


def walk_images(root: Path, extensions: tuple[str, ...]) -> Iterator[Path]:
    """Recursively yield image paths under `root` matching `extensions`.

    Extensions are matched case-insensitively. Hidden files and directories
    (starting with '.') are skipped. Symbolic links are NOT followed to
    avoid infinite loops on misconfigured systems.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Source folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {root}")

    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}

    # Use os.walk-like behavior but pathlib-native, with hidden-skip and no follow.
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except (PermissionError, OSError):
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir():
                    stack.append(entry)
                elif entry.is_file() and entry.suffix.lower() in ext_set:
                    yield entry
            except (PermissionError, OSError):
                continue


def safe_copy(src: Path, dst_dir: Path, *, new_name: str | None = None) -> Path:
    """Copy `src` into `dst_dir`. If destination exists, append `_1`, `_2`, ...

    Never overwrites. Preserves file metadata (mtime, mode). Creates `dst_dir`
    if missing.

    Returns the resolved destination path.
    """
    src = Path(src)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    name = new_name if new_name else src.name
    candidate = dst_dir / name
    if candidate.exists():
        stem = Path(name).stem
        suffix = Path(name).suffix
        i = 1
        while True:
            candidate = dst_dir / f"{stem}_{i}{suffix}"
            if not candidate.exists():
                break
            i += 1

    shutil.copy2(src, candidate)
    return candidate


def relative_to_root(path: Path, root: Path) -> str:
    """Best-effort relative path string. Falls back to absolute if not under root."""
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)
