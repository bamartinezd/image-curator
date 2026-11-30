from __future__ import annotations

import pytest


def test_face_detection_runs_with_the_installed_mediapipe_api(tmp_path):
    pytest.importorskip("mediapipe")
    from PIL import Image

    from image_curator.pipeline.stage5_rank import detect_faces

    image_path = tmp_path / "blank.jpg"
    Image.new("RGB", (256, 256), "black").save(image_path)

    num_faces, max_face_area = detect_faces(image_path)

    assert num_faces == 0
    assert max_face_area is None
