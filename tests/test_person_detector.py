import numpy as np
import pytest

from seohyeon_analyzer.models import DEFAULT_MODELS_DIR
from seohyeon_analyzer.person_detector import (
  Detection,
  PersonDetector,
  _letterbox,
  iou,
  nms,
  tile_offsets,
)

from conftest import ROOT


def box(x1, y1, x2, y2, score=0.9):
  return Detection(x1, y1, x2, y2, score)


def test_detection_properties():
  d = box(10, 20, 50, 120, 0.8768)
  assert (d.width, d.height) == (40, 100)
  assert d.foot == (30, 120)
  assert d.to_dict() == {"box": [10, 20, 50, 120], "score": 0.877}


def test_iou():
  assert iou(box(0, 0, 10, 10), box(0, 0, 10, 10)) == pytest.approx(1.0)
  assert iou(box(0, 0, 10, 10), box(5, 0, 15, 10)) == pytest.approx(1 / 3)
  assert iou(box(0, 0, 10, 10), box(10, 0, 20, 10)) == 0.0
  assert iou(box(0, 0, 10, 10), box(30, 30, 40, 40)) == 0.0


def test_nms_keeps_best_of_overlapping_boxes():
  a = box(0, 0, 10, 10, 0.6)
  b = box(1, 0, 11, 10, 0.9)  # a와 많이 겹친다
  c = box(50, 50, 60, 60, 0.5)
  assert nms([a, b, c], 0.5) == [b, c]
  # 기준을 높이면 둘 다 남는다.
  assert nms([a, b], 0.95) == [b, a]
  assert nms([], 0.5) == []


def test_tile_offsets():
  # 1920x1080: 1080 조각 둘로 전체를 덮고 240만큼 겹친다.
  assert tile_offsets(1920, 1080) == [0, 840]
  assert tile_offsets(1080, 1080) == [0]
  assert tile_offsets(720, 1280) == [0]
  offsets = tile_offsets(3840, 1080)
  assert offsets[0] == 0 and offsets[-1] == 3840 - 1080
  # 이웃 조각은 20% 이상 겹친다.
  assert all(b - a <= 1080 * 0.8 for a, b in zip(offsets, offsets[1:]))


def test_letterbox_keeps_ratio():
  image = np.full((100, 200, 3), 255, np.uint8)
  canvas, scale = _letterbox(image, 64)
  assert canvas.shape == (64, 64, 3)
  assert scale == pytest.approx(0.32)
  assert canvas[0, 0, 0] == 255 and canvas[31, 63, 0] == 255
  # 남는 아래쪽은 회색으로 채운다.
  assert canvas[40, 10, 0] == 114


def test_missing_model_file(tmp_path):
  with pytest.raises(FileNotFoundError, match="모델 파일이 없다"):
    PersonDetector(tmp_path / "none.onnx")


@pytest.fixture(scope="module")
def detector():
  path = ROOT / DEFAULT_MODELS_DIR / "yolox_s.onnx"
  if not path.is_file():
    pytest.skip("모델 파일이 없다: python -m seohyeon_analyzer.models yolox_s")
  return PersonDetector(path)


def test_finds_nobody_in_blank_image(detector):
  image = np.full((360, 640, 3), 200, np.uint8)
  assert detector.detect(image) == []


def test_boxes_stay_inside_image(detector):
  rng = np.random.default_rng(0)
  image = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
  detector_low = PersonDetector(detector.model_path, score_threshold=0.001)
  found = detector_low.detect(image)
  for d in found:
    assert 0 <= d.x1 < d.x2 <= 640 and 0 <= d.y1 < d.y2 <= 360
  assert found == sorted(found, key=lambda d: d.score, reverse=True)
