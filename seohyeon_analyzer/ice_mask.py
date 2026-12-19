"""S2 경기 인원 필터: 빙판 영역 찾기와 빙판 위 여부 판정.

빙판은 화면에서 밝고 채도가 낮은 큰 영역이다. 그 영역을 마스크로
만들고, 사람 박스의 발 바로 아래가 마스크 안이면 빙판 위(on_ice)로
본다. 몸 전체가 아니라 발 아래만 보는 이유는 두 가지다. 벤치 선수나
관중은 상체가 빙판과 겹쳐 보일 수 있다. 그리고 보드 근처의 빙판은
그늘져 어두워서 마스크가 실제 빙판보다 조금 안쪽에서 끝나는데, 발
아래쪽(카메라 쪽)은 빙판으로 잡힌다.

알려진 한계: 흰 보드가 빙판과 이어져 보이면 마스크에 함께 들어간다.
벤치 앞 보드에 붙어 선 선수는 구분이 어렵다.
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .geometry import Rect

ON_ICE = "on_ice"
OFF_ICE = "off_ice"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class IceSettings:
  """빙판 판정 기준. 영상에 따라 경기별로 바꿀 수 있다."""

  # 빙판으로 보는 색: 채도(0~255)가 이 값 이하이고
  max_saturation: int = 70
  # 밝기(0~255)가 이 값 이상
  min_value: int = 150
  # 마스크를 만들 때 쓰는 축소 화면의 너비(픽셀)
  work_width: int = 480
  # 가장 큰 덩어리의 이 비율보다 작은 덩어리는 빙판이 아니라고 본다
  min_component_ratio: float = 0.25
  # 화면의 이 비율보다 작으면 빙판이 없는 화면으로 본다
  min_area_ratio: float = 0.05
  # 발 아래로 살펴볼 범위(박스 높이 대비)
  foot_reach: float = 0.25
  # 발 아래에서 빙판이 차지하는 비율이 이 값 이상이면 on_ice
  on_ice_ratio: float = 0.5
  # 이 값 이하면 off_ice. 그 사이는 unknown
  off_ice_ratio: float = 0.15


class IceMask:
  """한 프레임의 빙판 영역. 좌표는 프레임 픽셀 기준으로 받는다."""

  def __init__(self, mask: np.ndarray, scale: float):
    self.mask = mask  # 축소 화면 크기의 bool 배열
    self.scale = scale  # 축소 화면 좌표 = 프레임 좌표 * scale

  @property
  def ratio(self) -> float:
    """화면에서 빙판이 차지하는 비율."""
    return float(self.mask.mean())

  def coverage(self, x1, y1, x2, y2) -> Optional[float]:
    """프레임 좌표 사각형 안에서 빙판이 차지하는 비율.

    사각형이 화면 밖이면 None.
    """
    h, w = self.mask.shape
    left = int(np.floor(max(0.0, x1) * self.scale))
    top = int(np.floor(max(0.0, y1) * self.scale))
    right = min(w, int(np.ceil(x2 * self.scale)))
    bottom = min(h, int(np.ceil(y2 * self.scale)))
    if right <= left or bottom <= top:
      return None
    return float(self.mask[top:bottom, left:right].mean())

  def to_image(self, width, height) -> np.ndarray:
    """프레임 크기의 흑백 이미지(빙판 255)."""
    return cv2.resize(
      self.mask.astype(np.uint8) * 255,
      (width, height),
      interpolation=cv2.INTER_NEAREST,
    )


def find_ice(
  image,
  settings: IceSettings = IceSettings(),
  exclude: Optional[Rect] = None,
) -> IceMask:
  """프레임에서 빙판 영역을 찾는다.

  exclude: 빙판에서 뺄 영역(점수판). 프레임 좌표다.
  """
  h, w = image.shape[:2]
  scale = min(1.0, settings.work_width / w)
  small = cv2.resize(
    image,
    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
    interpolation=cv2.INTER_AREA,
  )
  hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
  raw = (
    (hsv[..., 1] <= settings.max_saturation)
    & (hsv[..., 2] >= settings.min_value)
  ).astype(np.uint8)
  if exclude is not None:
    raw[
      int(exclude.y * scale) : int(np.ceil(exclude.bottom * scale)),
      int(exclude.x * scale) : int(np.ceil(exclude.right * scale)),
    ] = 0
  # 잡음과 얇게 이어진 부분(보드 위 흰 띠 등)을 끊는다.
  kernel = np.ones((5, 5), np.uint8)
  raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)

  count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
  mask = np.zeros(raw.shape, np.uint8)
  if count > 1:
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.max())
    if largest >= settings.min_area_ratio * raw.size:
      for index, area in enumerate(areas, start=1):
        if area < settings.min_component_ratio * largest:
          continue
        # 덩어리의 바깥 윤곽 안쪽을 모두 채운다. 빙판 위에 선 사람은
        # 빙판 색이 아니라서 구멍으로 남기 때문이다.
        part = (labels == index).astype(np.uint8)
        contours, _ = cv2.findContours(
          part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
  return IceMask(mask.astype(bool), scale)


def classify_on_ice(
  detection,
  ice: IceMask,
  frame_height: int,
  settings: IceSettings = IceSettings(),
) -> str:
  """사람 박스가 빙판 위인지 판정한다: on_ice / off_ice / unknown.

  박스 아래 변에서 그 아래로 박스 높이의 foot_reach만큼을 본다.
  발이 화면 아래로 잘렸으면 볼 수 없으므로 unknown이다.
  """
  if detection.y2 >= frame_height - 2:
    return UNKNOWN
  reach = max(6.0, detection.height * settings.foot_reach)
  margin = detection.width * 0.2
  coverage = ice.coverage(
    detection.x1 + margin,
    detection.y2,
    detection.x2 - margin,
    detection.y2 + reach,
  )
  if coverage is None:
    return UNKNOWN
  if coverage >= settings.on_ice_ratio:
    return ON_ICE
  if coverage <= settings.off_ice_ratio:
    return OFF_ICE
  return UNKNOWN
