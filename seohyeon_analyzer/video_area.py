"""검은 띠를 뺀 실제 영상 영역 찾기."""

from typing import Iterable, Optional

import numpy as np

from .geometry import Rect


def detect_video_area(
  images: Iterable[np.ndarray],
  black_level: int = 16,
) -> Optional[Rect]:
  """여러 프레임에서 한 번이라도 밝았던 영역의 테두리를 구한다.

  어두운 장면 한 장만 보면 영상 영역을 띠로 오인하므로 여러 장을
  함께 본다. 모든 프레임이 검으면 None을 돌려준다.
  """
  brightest = None
  for image in images:
    gray = image.max(axis=2) if image.ndim == 3 else image
    if brightest is None:
      brightest = gray.copy()
    else:
      if gray.shape != brightest.shape:
        raise ValueError("프레임 크기가 서로 다르다")
      np.maximum(brightest, gray, out=brightest)
  if brightest is None:
    return None

  lit = brightest > black_level
  # 압축 잡음으로 띠에 밝은 점이 몇 개 생겨도 무시하도록
  # 줄의 2% 이상이 밝을 때만 영상 영역으로 본다.
  rows = np.flatnonzero(lit.mean(axis=1) > 0.02)
  cols = np.flatnonzero(lit.mean(axis=0) > 0.02)
  if rows.size == 0 or cols.size == 0:
    return None
  return Rect(
    x=int(cols[0]),
    y=int(rows[0]),
    w=int(cols[-1] - cols[0] + 1),
    h=int(rows[-1] - rows[0] + 1),
  )
