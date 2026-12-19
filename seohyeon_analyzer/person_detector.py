"""S1 사람 검출.

일반 사람 검출 모델(YOLOX, ONNX)을 그대로 쓴다. 클래스는 "사람"
하나만 꺼낸다. 역할(스케이터/골리/심판)은 여기서 나누지 않는다.

모델: YOLOX (Megvii-BaseDetection/YOLOX), 코드와 가중치 Apache-2.0.
COCO 2017로 학습되었다. COCO 주석은 CC BY 4.0이고 사진은 Flickr
이용조건을 따른다. 가중치 파일은 `models/`에 두고 저장소에 넣지
않는다(models.py로 받는다).

모델 입력이 640x640으로 고정이라 1920x1080 화면을 통째로 줄이면 먼
선수가 너무 작아진다. 그래서 화면을 가로로 겹치게 나눈 조각마다
검출하고, 전체 화면 검출 결과와 합친 뒤 겹치는 박스를 정리한다.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

# 있으면 먼저 쓰는 가속 실행기. macOS의 CoreML은 CPU보다 10배 이상
# 빠르고 결과 차이는 소수점 셋째 자리 수준이다.
_FAST_PROVIDERS = ("CoreMLExecutionProvider",)
_STRIDES = (8, 16, 32)
_PAD_VALUE = 114
PERSON_CLASS = 0


@dataclass(frozen=True)
class Detection:
  """사람 박스 하나. 좌표는 입력 이미지 기준 픽셀이다."""

  x1: float
  y1: float
  x2: float
  y2: float
  score: float

  @property
  def width(self) -> float:
    return self.x2 - self.x1

  @property
  def height(self) -> float:
    return self.y2 - self.y1

  @property
  def foot(self) -> Tuple[float, float]:
    """발 위치로 보는 점: 박스 아래 변의 가운데."""
    return ((self.x1 + self.x2) / 2, self.y2)

  def to_dict(self) -> dict:
    return {
      "box": [round(v, 1) for v in (self.x1, self.y1, self.x2, self.y2)],
      "score": round(self.score, 3),
    }


def iou(a, b) -> float:
  """두 박스(x1, y1, x2, y2 속성)의 겹침 비율."""
  w = min(a.x2, b.x2) - max(a.x1, b.x1)
  h = min(a.y2, b.y2) - max(a.y1, b.y1)
  if w <= 0 or h <= 0:
    return 0.0
  inter = w * h
  union = a.width * a.height + b.width * b.height - inter
  return inter / union if union > 0 else 0.0


def tile_offsets(width: int, height: int, min_overlap: float = 0.2):
  """화면을 한 변이 height인 정사각형 조각으로 가로로 나눈다.

  조각의 왼쪽 x 좌표 목록을 돌려준다. 이웃 조각은 조각 너비의
  min_overlap 이상 겹친다. 화면이 세로로 길거나 정사각형이면 [0].
  """
  if width <= height:
    return [0]
  step = height * (1 - min_overlap)
  count = int(np.ceil((width - height) / step)) + 1
  return [
    int(round(i * (width - height) / (count - 1))) for i in range(count)
  ]


def _letterbox(image, size):
  """비율을 지키며 size x size 왼쪽 위에 맞춰 넣는다. (결과, 배율)"""
  h, w = image.shape[:2]
  scale = min(size / h, size / w)
  resized = cv2.resize(
    image,
    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
    interpolation=cv2.INTER_LINEAR,
  )
  canvas = np.full((size, size, 3), _PAD_VALUE, np.uint8)
  canvas[: resized.shape[0], : resized.shape[1]] = resized
  return canvas, scale


def _grid(size):
  """YOLOX 출력 줄마다의 격자 좌표와 간격."""
  centers = []
  strides = []
  for stride in _STRIDES:
    n = size // stride
    ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    centers.append(np.stack([xs, ys], axis=-1).reshape(-1, 2))
    strides.append(np.full((n * n, 1), stride))
  return np.concatenate(centers), np.concatenate(strides)


def nms(detections: Sequence[Detection], iou_threshold: float):
  """점수가 높은 박스부터 남기고, 많이 겹치는 박스를 버린다."""
  kept: List[Detection] = []
  for d in sorted(detections, key=lambda d: d.score, reverse=True):
    if all(iou(d, k) < iou_threshold for k in kept):
      kept.append(d)
  return kept


class PersonDetector:
  """YOLOX ONNX 모델로 사람을 찾는다.

  score_threshold: 이 점수 미만의 박스는 버린다.
  nms_threshold: 겹침 비율이 이 값 이상이면 같은 사람으로 본다.
  use_tiles: 화면을 조각으로 나눠 작은 사람을 더 찾는다.
  accelerate: 기기의 가속 실행기가 있으면 쓴다. 없으면 CPU로 돈다.
  """

  def __init__(
    self,
    model_path,
    score_threshold: float = 0.3,
    nms_threshold: float = 0.5,
    use_tiles: bool = True,
    accelerate: bool = True,
  ):
    import onnxruntime as ort

    self.model_path = Path(model_path)
    if not self.model_path.is_file():
      raise FileNotFoundError(
        f"모델 파일이 없다: {self.model_path}. "
        "python -m seohyeon_analyzer.models로 받는다"
      )
    self.score_threshold = score_threshold
    self.nms_threshold = nms_threshold
    self.use_tiles = use_tiles
    providers = ["CPUExecutionProvider"]
    if accelerate:
      available = ort.get_available_providers()
      providers = [
        p for p in _FAST_PROVIDERS if p in available
      ] + providers
    self._session = ort.InferenceSession(
      str(self.model_path), providers=providers
    )
    self.providers = self._session.get_providers()
    model_input = self._session.get_inputs()[0]
    self._input_name = model_input.name
    self._size = int(model_input.shape[2])
    self._centers, self._strides = _grid(self._size)

  def _detect_region(self, image, offset_x=0, offset_y=0):
    canvas, scale = _letterbox(image, self._size)
    blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    output = self._session.run(None, {self._input_name: blob})[0][0]

    scores = output[:, 4] * output[:, 5 + PERSON_CLASS]
    keep = scores >= self.score_threshold
    if not keep.any():
      return []
    xy = (output[keep, :2] + self._centers[keep]) * self._strides[keep]
    wh = np.exp(output[keep, 2:4]) * self._strides[keep]
    h, w = image.shape[:2]
    result = []
    for (cx, cy), (bw, bh), score in zip(xy, wh, scores[keep]):
      x1 = float(np.clip((cx - bw / 2) / scale, 0, w)) + offset_x
      y1 = float(np.clip((cy - bh / 2) / scale, 0, h)) + offset_y
      x2 = float(np.clip((cx + bw / 2) / scale, 0, w)) + offset_x
      y2 = float(np.clip((cy + bh / 2) / scale, 0, h)) + offset_y
      if x2 - x1 >= 1 and y2 - y1 >= 1:
        result.append(Detection(x1, y1, x2, y2, float(score)))
    return result

  def detect(self, image) -> List[Detection]:
    """BGR 이미지에서 사람 박스를 찾아 점수가 높은 순으로 돌려준다."""
    h, w = image.shape[:2]
    found = self._detect_region(image)
    offsets = tile_offsets(w, h) if self.use_tiles else [0]
    if len(offsets) > 1:
      for x in offsets:
        tile = self._detect_region(image[:, x : x + h], offset_x=x)
        # 조각 경계에서 잘린 박스는 이웃 조각이나 전체 화면 결과에
        # 온전한 박스가 있으므로 버린다.
        found.extend(
          d for d in tile
          if (d.x1 > x + 2 or x == 0) and (d.x2 < x + h - 2 or x + h >= w)
        )
    return nms(found, self.nms_threshold)
