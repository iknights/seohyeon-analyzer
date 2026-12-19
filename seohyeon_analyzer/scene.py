"""S0 장면 유형 분류.

영상을 컷 단위 구간으로 나누고 구간마다 유형을 붙인다.

- wide: 경기 화면. 빙판이 보이고 사람이 작다.
- close: 근접 화면. 빙판 위 사람이 화면에 크게 잡힌다.
- other: 빙판이 거의 없는 화면(그래픽, 관중, 대기 화면).

컷 경계는 이웃한 표본 프레임의 색 분포 차이로 찾는다. 유형은 빙판
비율과 사람 크기로 정하는 규칙이다. 기준값은 정답 라벨로 조정하기
전의 초기값이다.

아직 하지 않는 것: 리플레이 판별, 점수판의 피리어드·경기 시계 읽기.
"""

from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

WIDE = "wide"
CLOSE = "close"
OTHER = "other"


@dataclass(frozen=True)
class SceneSettings:
  """장면 판정 기준. 영상에 따라 경기별로 바꿀 수 있다."""

  # 이웃 프레임의 색 분포 거리(0~1)가 이 값 이상이면 컷으로 본다
  cut_distance: float = 0.45
  # 빙판 비율이 이 값 미만이면 other
  min_ice_ratio: float = 0.15
  # 빙판 위 사람 키(화면 높이 대비)의 중앙값이 이 값 이상이면 close
  close_person_height: float = 0.45


@dataclass(frozen=True)
class Segment:
  """컷과 컷 사이의 한 구간. end_sec는 마지막 프레임의 시각이다."""

  start_sec: float
  end_sec: float
  scene_type: str
  frame_count: int

  def to_dict(self) -> dict:
    return {
      "start_sec": round(self.start_sec, 3),
      "end_sec": round(self.end_sec, 3),
      "scene_type": self.scene_type,
      "frame_count": self.frame_count,
    }


def frame_signature(image) -> np.ndarray:
  """프레임의 색 분포. 컷 경계를 찾는 데 쓴다."""
  small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
  hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
  hist = cv2.calcHist(
    [hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]
  )
  return (hist / max(1.0, float(hist.sum()))).astype(np.float32).ravel()


def signature_distance(a, b) -> float:
  """두 색 분포의 거리. 같으면 0, 전혀 다르면 1 (Hellinger 거리)."""
  overlap = float(np.sqrt(a * b).sum())
  return float(np.sqrt(max(0.0, 1.0 - overlap)))


def classify_frame(
  ice_ratio: float,
  on_ice_heights: Sequence[float],
  settings: SceneSettings = SceneSettings(),
) -> str:
  """프레임 한 장의 장면 유형.

  on_ice_heights: 빙판 위 사람들의 키(화면 높이 대비 0~1).
  """
  if ice_ratio < settings.min_ice_ratio:
    return OTHER
  if (
    len(on_ice_heights) > 0
    and float(np.median(on_ice_heights)) >= settings.close_person_height
  ):
    return CLOSE
  return WIDE


def build_segments(
  times: Sequence[float],
  frame_types: Sequence[str],
  distances: Sequence[Optional[float]],
  settings: SceneSettings = SceneSettings(),
) -> List[Segment]:
  """프레임별 결과를 컷 단위 구간으로 묶는다.

  distances[i]는 i번째 프레임과 바로 앞 프레임의 색 분포 거리다
  (첫 프레임은 None). 구간의 유형은 구간 안 프레임들의 다수결이다.
  """
  if not len(times) == len(frame_types) == len(distances):
    raise ValueError("times, frame_types, distances의 길이가 다르다")
  segments = []
  start = 0
  for i in range(1, len(times) + 1):
    at_end = i == len(times)
    if not at_end and (
      distances[i] is None or distances[i] < settings.cut_distance
    ):
      continue
    votes = Counter(frame_types[start:i]).most_common()
    segments.append(
      Segment(
        start_sec=times[start],
        end_sec=times[i - 1],
        # 표가 같으면 프레임 순서가 빠른 유형이 이긴다(Counter 순서).
        scene_type=votes[0][0],
        frame_count=i - start,
      )
    )
    start = i
  return segments
