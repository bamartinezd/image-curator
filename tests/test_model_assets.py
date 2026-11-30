from __future__ import annotations

import hashlib
import io
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError

import pytest

from image_curator.core import model_assets


def test_face_model_cache_dir_uses_platform_user_cache(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(model_assets.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert model_assets.face_model_cache_dir() == tmp_path / "image-curator" / "models"

    monkeypatch.setattr(model_assets.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert model_assets.face_model_cache_dir() == (
        tmp_path / "xdg" / "image-curator" / "models"
    )

    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert model_assets.face_model_cache_dir() == (
        tmp_path / ".cache" / "image-curator" / "models"
    )


def test_face_model_cache_rejects_relative_xdg_cache_home(monkeypatch):
    monkeypatch.setattr(model_assets.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/cache")

    with pytest.raises(model_assets.ModelAssetError, match="must be absolute"):
        model_assets.face_model_cache_dir()


def test_face_model_download_is_verified_and_reused(monkeypatch, tmp_path: Path):
    payload = b"verified face model"
    expected_digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(model_assets.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(model_assets, "FACE_MODEL_SHA256", expected_digest)
    downloads = []

    def fake_urlopen(url, *, timeout):
        downloads.append((url, timeout))
        return io.BytesIO(payload)

    monkeypatch.setattr(model_assets, "urlopen", fake_urlopen)

    model_path = model_assets.get_face_model_path()

    assert model_path.read_bytes() == payload
    assert downloads == [(model_assets.FACE_MODEL_URL, 30)]
    assert model_assets.get_face_model_path() == model_path
    assert len(downloads) == 1


def test_corrupt_cached_face_model_is_rejected_without_redownloading(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setattr(model_assets.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    model_path = model_assets.face_model_cache_dir() / model_assets.FACE_MODEL_FILENAME
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"corrupt")
    monkeypatch.setattr(
        model_assets,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("A corrupt cache must not trigger download"),
    )

    with pytest.raises(model_assets.ModelAssetError, match="failed SHA-256 verification"):
        model_assets.get_face_model_path()


def test_downloaded_face_model_with_wrong_digest_is_not_cached(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(model_assets.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(model_assets, "urlopen", lambda *args, **kwargs: io.BytesIO(b"wrong"))

    with pytest.raises(model_assets.ModelAssetError, match="failed SHA-256 verification"):
        model_assets.get_face_model_path()

    cache_dir = model_assets.face_model_cache_dir()
    assert not (cache_dir / model_assets.FACE_MODEL_FILENAME).exists()
    assert list(cache_dir.iterdir()) == []


def test_download_failure_has_actionable_error(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(model_assets.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    def fail_download(url, *, timeout):
        raise URLError("offline")

    monkeypatch.setattr(model_assets, "urlopen", fail_download)

    with pytest.raises(model_assets.ModelAssetError, match="first face-detection run requires network"):
        model_assets.get_face_model_path()

    assert list(model_assets.face_model_cache_dir().iterdir()) == []


def test_interrupted_download_has_actionable_error(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(model_assets.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    class InterruptedResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            raise IncompleteRead(b"partial response")

    monkeypatch.setattr(
        model_assets,
        "urlopen",
        lambda *args, **kwargs: InterruptedResponse(),
    )

    with pytest.raises(model_assets.ModelAssetError, match="requires network access"):
        model_assets.get_face_model_path()

    assert list(model_assets.face_model_cache_dir().iterdir()) == []
