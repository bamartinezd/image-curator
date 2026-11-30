from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest


def test_face_detection_preserves_count_and_area_ratio_contract(monkeypatch):
    from image_curator.pipeline.stage5_rank import _detect_faces_with_detector

    def detection(score, width, height):
        return SimpleNamespace(
            categories=[SimpleNamespace(score=score)],
            bounding_box=SimpleNamespace(width=width, height=height),
        )

    fake_mediapipe = SimpleNamespace(
        ImageFormat=SimpleNamespace(SRGB=object()),
        Image=lambda *, image_format, data: data,
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe)

    detections = [
        detection(0.49, 200, 100),
        detection(0.5, 50, 40),
        detection(0.9, 300, 120),
    ]
    detector = SimpleNamespace(
        detect=lambda image: SimpleNamespace(detections=detections)
    )
    image_array = SimpleNamespace(shape=(100, 200, 3))

    assert _detect_faces_with_detector(image_array, detector) == (2, 1.0)


def test_face_detection_runs_with_the_installed_mediapipe_api(tmp_path, monkeypatch):
    pytest.importorskip("mediapipe")
    from PIL import Image

    from image_curator.core import model_assets
    from image_curator.pipeline.stage5_rank import detect_faces

    image_path = tmp_path / "blank.jpg"
    Image.new("RGB", (256, 256), "black").save(image_path)

    num_faces, max_face_area = detect_faces(image_path)

    assert num_faces == 0
    assert max_face_area is None

    monkeypatch.setattr(
        model_assets,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("A valid cached model should work offline"),
    )
    assert detect_faces(image_path) == (0, None)


def test_face_model_setup_error_does_not_clear_rank_state(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from image_curator.pipeline import stage5_rank

    class FakeCursor:
        def fetchall(self):
            return [{"id": 1, "path": str(tmp_path / "photo.jpg")}]

    class FakeConnection:
        def __init__(self):
            self.statements = []
            self.closed = False

        def execute(self, statement):
            self.statements.append(statement)
            return FakeCursor()

        def close(self):
            self.closed = True

    conn = FakeConnection()
    monkeypatch.setattr(stage5_rank.db_mod, "connect", lambda _: conn)

    def fail_detector_setup():
        raise RuntimeError("model asset unavailable")

    monkeypatch.setattr(stage5_rank, "_create_face_detector", fail_detector_setup)
    cfg = SimpleNamespace(paths=SimpleNamespace(database=tmp_path / "curator.db"))

    with pytest.raises(RuntimeError, match="model asset unavailable"):
        stage5_rank.run(cfg)

    assert conn.closed
    assert all("UPDATE photos SET" not in statement for statement in conn.statements)
