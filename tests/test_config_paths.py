from __future__ import annotations

import os
from pathlib import Path

import pytest

from image_curator.core.config import _resolve_path


def test_relative_config_path_resolves_from_config_directory(tmp_path: Path):
    assert _resolve_path("photos", tmp_path) == tmp_path / "photos"


@pytest.mark.skipif(os.name == "nt", reason="Windows paths are native on Windows.")
@pytest.mark.parametrize(
    "windows_path",
    ["C:/Users/Example/Pictures", "//server/share/Pictures"],
)
def test_windows_paths_are_rejected_on_non_windows(tmp_path: Path, windows_path: str):
    with pytest.raises(ValueError, match="cannot be used on this platform"):
        _resolve_path(windows_path, tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows paths are native on Windows.")
def test_windows_absolute_path_is_accepted_on_windows(tmp_path: Path):
    value = "C:/Users/Example/Pictures"
    assert _resolve_path(value, tmp_path) == Path(value).resolve()
