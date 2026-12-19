"""카메라 움직임 추정.

중계 카메라는 경기를 따라 돌고 확대한다. 그러면 가만히 선 사람도
화면에서는 크게 움직여, 박스 겹침으로 짝짓는 Tracking이 끊긴다.
이웃 프레임 사이에서 배경이 움직인 양(이동·확대·회전)을 구해 Track의
예측 위치를 그만큼 옮긴다(BoT-SORT의 카메라 움직임 보정).

배경의 특징점을 따라가 구한다. 사람 박스 안의 점은 사람의 움직임이
섞이므로 쓰지 않는다.
"""

from typing import Optional, Sequence

import cv2
import numpy as np

_WORK_WIDTH = 480
_MIN_POINTS = 12


class CameraMotion:
  """프레임을 차례로 받아 직전 프레임에서 이번 프레임으로의 움직임을
  돌려준다."""

  def __init__(self):
    self._previous = None

  def reset(self):
    """컷 뒤에는 앞 프레임과 이어지지 않으므로 기억을 지운다."""
    self._previous = None

  def update(self, image, boxes: Sequence = ()) -> Optional[np.ndarray]:
    """2x3 변환 행렬(프레임 좌표)을 돌려준다.

    앞 프레임의 점 (x, y)는 이번 프레임에서 M @ (x, y, 1)에 있다.
    첫 프레임이거나 구할 수 없으면 None.
    boxes: 이번 프레임의 사람 박스 (x1, y1, x2, y2) 목록.
    """
    h, w = image.shape[:2]
    scale = min(1.0, _WORK_WIDTH / w)
    small = cv2.resize(
      image,
      (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
      interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray.shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
      mask[
        max(0, int(y1 * scale)) : int(np.ceil(y2 * scale)),
        max(0, int(x1 * scale)) : int(np.ceil(x2 * scale)),
      ] = 0
    previous = self._previous
    self._previous = (gray, mask)
    if previous is None:
      return None

    old_gray, old_mask = previous
    points = cv2.goodFeaturesToTrack(
      old_gray, maxCorners=300, qualityLevel=0.01, minDistance=6,
      mask=old_mask,
    )
    if points is None or len(points) < _MIN_POINTS:
      return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
      old_gray, gray, points, None, winSize=(21, 21), maxLevel=3
    )
    ok = status.ravel() == 1
    if ok.sum() < _MIN_POINTS:
      return None
    matrix, inliers = cv2.estimateAffinePartial2D(
      points[ok], moved[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0
    )
    if matrix is None or inliers is None or inliers.sum() < _MIN_POINTS:
      return None
    # 축소 화면에서 구한 이동량을 프레임 좌표로 바꾼다.
    matrix = matrix.copy()
    matrix[:, 2] /= scale
    return matrix
