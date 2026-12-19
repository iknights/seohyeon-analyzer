"""프레임 입력부.

분석 단계는 FrameSource만 바라본다. PoC는 원본 영상 파일
(VideoFileSource)을 쓰고, 나중에 화면 캡처 입력으로 교체한다.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from .geometry import Rect


@dataclass(frozen=True)
class Frame:
  """프레임 한 장.

  index: 원본 영상에서의 프레임 번호(0부터).
  time_sec: 원본 영상 기준 시각(초). YouTube 시각이 아니다.
  image: BGR 이미지. video_area가 지정되면 잘라낸 결과다.
  """

  index: int
  time_sec: float
  image: np.ndarray


class FrameSource(ABC):
  """프레임을 시간순으로 공급하는 입력의 공통 형태."""

  @property
  @abstractmethod
  def fps(self) -> float:
    """원본의 초당 프레임 수."""

  @property
  @abstractmethod
  def frame_size(self) -> tuple:
    """공급되는 이미지의 (너비, 높이)."""

  @abstractmethod
  def frames(self) -> Iterator[Frame]:
    """프레임을 시간순으로 하나씩 돌려준다."""


class VideoFileSource(FrameSource):
  """영상 파일에서 프레임을 읽는다.

  sample_fps: 초당 몇 장을 꺼낼지. None이면 모든 프레임.
  start_sec, end_sec: 처리할 구간(원본 시각). end_sec는 포함하지 않는다.
  video_area: 검은 띠 등을 뺀 실제 영상 영역. None이면 전체.

  시각은 "프레임 번호 / fps"로 계산한다. 프레임 간격이 일정하지
  않은 파일(가변 프레임률)에서는 실제 시각과 어긋날 수 있다.
  """

  def __init__(
    self,
    path,
    sample_fps: Optional[float] = None,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    video_area: Optional[Rect] = None,
  ):
    self.path = Path(path)
    if not self.path.is_file():
      raise FileNotFoundError(f"영상 파일이 없다: {self.path}")
    if sample_fps is not None and sample_fps <= 0:
      raise ValueError(f"sample_fps는 0보다 커야 한다: {sample_fps}")
    if start_sec < 0:
      raise ValueError(f"start_sec는 0 이상이어야 한다: {start_sec}")
    if end_sec is not None and end_sec <= start_sec:
      raise ValueError("end_sec는 start_sec보다 커야 한다")

    cap = self._open()
    try:
      self._fps = float(cap.get(cv2.CAP_PROP_FPS))
      width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
      height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
      self._frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
      cap.release()

    if self._fps <= 0 or width <= 0 or height <= 0:
      raise ValueError(f"영상 정보를 읽을 수 없다: {self.path}")
    if video_area is not None and not video_area.fits_in(width, height):
      raise ValueError(
        f"video_area {video_area}가 영상 크기 "
        f"{width}x{height}를 벗어난다"
      )

    self._raw_size = (width, height)
    self.sample_fps = sample_fps
    self.start_sec = start_sec
    self.end_sec = end_sec
    self.video_area = video_area

  def _open(self):
    cap = cv2.VideoCapture(str(self.path))
    if not cap.isOpened():
      cap.release()
      raise ValueError(f"영상 파일을 열 수 없다: {self.path}")
    return cap

  @property
  def fps(self) -> float:
    return self._fps

  @property
  def frame_size(self) -> tuple:
    if self.video_area is not None:
      return (self.video_area.w, self.video_area.h)
    return self._raw_size

  @property
  def duration_sec(self) -> float:
    """영상 전체 길이(초). 파일 머리 정보 기준의 추정값이다."""
    return self._frame_count / self._fps

  def frames(self) -> Iterator[Frame]:
    cap = self._open()
    try:
      index = int(round(self.start_sec * self._fps))
      if index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
      # 다음에 꺼낼 표본 시각. sample_fps가 없으면 쓰지 않는다.
      step = None if self.sample_fps is None else 1.0 / self.sample_fps
      taken = 0
      half_frame = 0.5 / self._fps

      while True:
        time_sec = index / self._fps
        if self.end_sec is not None and time_sec >= self.end_sec:
          break
        # grab은 디코딩 없이 다음 프레임으로 넘어간다.
        if not cap.grab():
          break
        wanted = True
        if step is not None:
          target = self.start_sec + taken * step
          wanted = time_sec + half_frame >= target
        if wanted:
          ok, image = cap.retrieve()
          if not ok:
            break
          if self.video_area is not None:
            image = self.video_area.crop(image)
          taken += 1
          yield Frame(index=index, time_sec=time_sec, image=image)
        index += 1
    finally:
      cap.release()
