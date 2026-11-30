from __future__ import annotations

import os
import sys
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from image_curator.core import hashing

FACE_MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range"
    "/resolve/6bc74b6a14695b84caafcfb763b14ee633f02f60/blaze_face_full_range.tflite"
)
FACE_MODEL_SHA256 = "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b"
FACE_MODEL_FILENAME = (
    "blaze_face_full_range-6bc74b6a14695b84caafcfb763b14ee633f02f60.tflite"
)

_DOWNLOAD_CHUNK_SIZE = 64 * 1024
_DOWNLOAD_TIMEOUT_SECONDS = 30


class ModelAssetError(RuntimeError):
    pass


def face_model_cache_dir() -> Path:
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        root = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    elif sys.platform.startswith("linux"):
        xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
        root = Path(xdg_cache_home) if xdg_cache_home else Path.home() / ".cache"
    else:
        raise ModelAssetError("Face-model caching is supported on Windows and Linux.")

    if not root.is_absolute():
        raise ModelAssetError(f"Face-model cache base path must be absolute: {root}")

    return root / "image-curator" / "models"


def get_face_model_path() -> Path:
    cache_dir = face_model_cache_dir()
    model_path = cache_dir / FACE_MODEL_FILENAME

    if model_path.exists():
        _verify_model(model_path)
        return model_path

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ModelAssetError(
            f"Cannot create face-model cache directory {cache_dir}: {exc}"
        ) from exc

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{FACE_MODEL_FILENAME}.",
            suffix=".tmp",
            dir=cache_dir,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urlopen(FACE_MODEL_URL, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response:
                while chunk := response.read(_DOWNLOAD_CHUNK_SIZE):
                    temporary_file.write(chunk)

        _verify_model(temporary_path)
        os.replace(temporary_path, model_path)
        return model_path
    except ModelAssetError:
        raise
    except (OSError, HTTPException) as exc:
        raise ModelAssetError(
            "Could not download or install the face detector model. "
            "The first face-detection run requires network access and a writable "
            f"model cache ({cache_dir}): {exc}"
        ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _verify_model(path: Path) -> None:
    try:
        actual_sha256 = hashing.sha256(path)
    except OSError as exc:
        raise ModelAssetError(f"Cannot read face detector model {path}: {exc}") from exc

    if actual_sha256 != FACE_MODEL_SHA256:
        raise ModelAssetError(
            f"Face detector model {path} failed SHA-256 verification. "
            f"Expected {FACE_MODEL_SHA256}, got {actual_sha256}. "
            "Remove the invalid cached file and retry."
        )
