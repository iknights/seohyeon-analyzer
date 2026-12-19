"""S3 Tracking: ByteTrack.

프레임마다의 사람 박스를 이어 짧은 Track 조각을 만든다. 조각은 한
사람의 연속 구간이다.

ByteTrack(Zhang 외, 2022)의 방법을 따른다. 점수가 높은 박스를 먼저
기존 Track에 붙이고, 남은 Track에 점수가 낮은 박스를 붙인다. 가려져
점수가 낮아진 사람을 놓치지 않기 위해서다. 위치 예측은 Kalman
필터(등속 모형)이고 짝짓기 기준은 박스의 겹침 비율이다.

원칙: 여기서는 조각을 길게 잇지 않는다. 확신 없는 연결은 끊어 두고
뒤 단계(S7)에서 번호·팀 근거로 묶는다. 그래서 놓친 Track을 되살리는
시간을 짧게 둔다.
"""

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .person_detector import Detection

_STD_POSITION = 1.0 / 20
_STD_VELOCITY = 1.0 / 160


@dataclass(frozen=True)
class TrackerSettings:
  # 이 점수 이상인 박스를 먼저 짝짓는다
  high_score: float = 0.5
  # 이 점수 이상이고 high_score 미만인 박스는 남은 Track에만 붙인다
  low_score: float = 0.1
  # 새 Track을 시작할 수 있는 최소 점수
  new_track_score: float = 0.6
  # 첫 짝짓기에서 허용하는 최소 겹침 비율
  match_iou: float = 0.2
  # 낮은 점수 박스 짝짓기에서 허용하는 최소 겹침 비율
  low_match_iou: float = 0.5
  # 놓친 Track을 이 프레임 수만큼만 기다렸다가 끝낸다
  max_lost_frames: int = 5


class _Kalman:
  """박스 (가운데 x, 가운데 y, 가로세로 비, 높이)와 그 속도를 추정."""

  def __init__(self, box):
    self.mean = np.concatenate([box, np.zeros(4)])
    h = box[3]
    std = [
      2 * _STD_POSITION * h, 2 * _STD_POSITION * h, 1e-2,
      2 * _STD_POSITION * h,
      10 * _STD_VELOCITY * h, 10 * _STD_VELOCITY * h, 1e-5,
      10 * _STD_VELOCITY * h,
    ]
    self.cov = np.diag(np.square(std))

  def predict(self):
    h = self.mean[3]
    std = [
      _STD_POSITION * h, _STD_POSITION * h, 1e-2, _STD_POSITION * h,
      _STD_VELOCITY * h, _STD_VELOCITY * h, 1e-5, _STD_VELOCITY * h,
    ]
    motion = np.eye(8)
    motion[:4, 4:] = np.eye(4)
    self.mean = motion @ self.mean
    self.cov = motion @ self.cov @ motion.T + np.diag(np.square(std))

  def move_camera(self, matrix):
    """카메라가 움직인 만큼 위치·크기·속도를 옮긴다."""
    linear = matrix[:, :2]
    zoom = float(np.sqrt(abs(np.linalg.det(linear))))
    self.mean[:2] = linear @ self.mean[:2] + matrix[:, 2]
    self.mean[4:6] = linear @ self.mean[4:6]
    self.mean[3] *= zoom
    self.mean[7] *= zoom

  def update(self, box):
    h = self.mean[3]
    std = [_STD_POSITION * h, _STD_POSITION * h, 1e-1, _STD_POSITION * h]
    project = np.eye(4, 8)
    projected_cov = project @ self.cov @ project.T
    projected_cov += np.diag(np.square(std))
    gain = np.linalg.solve(projected_cov, project @ self.cov).T
    self.mean = self.mean + gain @ (box - project @ self.mean)
    self.cov = self.cov - gain @ projected_cov @ gain.T


def _to_xyah(d):
  return np.array(
    [(d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2, d.width / d.height, d.height]
  )


class _Track:
  def __init__(self, track_id, detection, frame):
    self.track_id = track_id
    self.kalman = _Kalman(_to_xyah(detection))
    self.hits = 1
    self.last_frame = frame

  @property
  def box(self):
    """예측한 현재 박스 (x1, y1, x2, y2)."""
    cx, cy, ratio, h = self.kalman.mean[:4]
    w = ratio * h
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _iou_matrix(tracks, detections):
  if not tracks or not detections:
    return np.zeros((len(tracks), len(detections)))
  a = np.array([t.box for t in tracks])[:, None, :]
  b = np.array([(d.x1, d.y1, d.x2, d.y2) for d in detections])[None]
  w = np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])
  h = np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])
  inter = np.clip(w, 0, None) * np.clip(h, 0, None)
  area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
  area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
  union = area_a + area_b - inter
  return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def _match(tracks, detections, min_iou):
  """겹침 비율 합이 가장 크게 짝짓는다.

  (짝 목록, 남은 Track 번호, 남은 박스 번호)를 돌려준다.
  """
  overlap = _iou_matrix(tracks, detections)
  pairs = []
  if overlap.size:
    rows, cols = linear_sum_assignment(-overlap)
    pairs = [
      (r, c) for r, c in zip(rows, cols) if overlap[r, c] >= min_iou
    ]
  used_tracks = {r for r, _ in pairs}
  used_dets = {c for _, c in pairs}
  return (
    pairs,
    [i for i in range(len(tracks)) if i not in used_tracks],
    [i for i in range(len(detections)) if i not in used_dets],
  )


class ByteTracker:
  """프레임마다 update를 불러 박스에 Track 번호를 붙인다."""

  def __init__(self, settings: TrackerSettings = TrackerSettings()):
    self.settings = settings
    self._tracks: List[_Track] = []
    self._next_id = 1
    self._frame = 0

  def reset(self):
    """진행 중인 Track을 모두 끝낸다. 컷 경계에서 부른다.

    Track 번호는 이어서 센다. 컷 앞뒤의 Track은 서로 다른 번호다.
    """
    self._tracks = []

  def update(
    self, detections: Sequence[Detection], camera_motion=None
  ) -> List[Tuple[int, Detection]]:
    """이번 프레임의 박스를 Track에 붙인다.

    (Track 번호, 박스) 목록을 돌려준다. Track에 붙지 못한 박스와
    low_score 미만의 박스는 결과에 없다.
    camera_motion: 직전 프레임에서 이번 프레임으로의 카메라 움직임
    (2x3 행렬, camera_motion.py). 주면 예측 위치를 그만큼 옮긴다.
    """
    s = self.settings
    self._frame += 1
    for track in self._tracks:
      track.kalman.predict()
      if camera_motion is not None:
        track.kalman.move_camera(camera_motion)

    high = [d for d in detections if d.score >= s.high_score]
    low = [d for d in detections if s.low_score <= d.score < s.high_score]
    result = []

    def assign(track, detection):
      track.kalman.update(_to_xyah(detection))
      track.hits += 1
      track.last_frame = self._frame
      result.append((track.track_id, detection))

    # 1단계: 점수가 높은 박스와 모든 Track
    pairs, rest_tracks, rest_high = _match(self._tracks, high, s.match_iou)
    for t, d in pairs:
      assign(self._tracks[t], high[d])

    # 2단계: 바로 앞 프레임까지 이어지던 Track과 점수가 낮은 박스
    candidates = [
      self._tracks[i] for i in rest_tracks
      if self._tracks[i].last_frame == self._frame - 1
    ]
    pairs, _, _ = _match(candidates, low, s.low_match_iou)
    for t, d in pairs:
      assign(candidates[t], low[d])

    # 한 번만 보이고 이어지지 않은 Track은 바로 버린다. 오래 놓친
    # Track은 끝낸다.
    self._tracks = [
      t for t in self._tracks
      if t.last_frame == self._frame
      or (
        t.hits > 1
        and self._frame - t.last_frame <= s.max_lost_frames
      )
    ]

    # 짝을 찾지 못한 높은 점수 박스로 새 Track을 시작한다.
    for i in rest_high:
      if high[i].score >= s.new_track_score:
        track = _Track(self._next_id, high[i], self._frame)
        self._next_id += 1
        self._tracks.append(track)
        result.append((track.track_id, high[i]))
    return result
