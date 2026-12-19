"""S5 팀 분류 (Track 단위).

상의 색으로 Track을 "두 팀 + 그 외"로 나눈다. 한 프레임의 색은
조명·가림에 흔들리므로 Track의 프레임들이 투표한다.

방법: 박스마다 상의 영역의 색 특징을 뽑고, 빙판 위 Track들의 대표
색을 세 묶음으로 나눈다(두 팀과 심판 등 그 외). 경기 설정에 팀 색이
있으면 그 색에 가장 가까운 묶음이 그 팀이 된다. 없으면 화면에 오래
잡힌 두 묶음을 A팀·B팀으로 부른다.

역할 분류(M6)가 아직 없어 심판은 "그 외" 묶음으로 임시로 걸러진다.
골리는 장비 색 때문에 잘못 분류될 수 있다.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import cv2
import numpy as np

from .jersey import crop_region

OTHER = "other"
UNKNOWN = "unknown"
AUTO_TEAM_KEYS = ("A", "B")

# Lab 밝기(0~255)가 이보다 낮으면 어두운 화소, 높으면 밝은 화소
_DARK = 70
_BRIGHT = 150
# 색 성분(a, b)을 비율(0~100)과 견줄 수 있게 키우는 값
_CHROMA_WEIGHT = 2.0


@dataclass(frozen=True)
class TeamSettings:
  # Track의 프레임 중 이 비율 이상이 같은 묶음이어야 확정한다
  min_vote_ratio: float = 0.8
  # "그 외" 표가 이 비율 이상이면 팀으로 확정하지 않는다
  max_other_ratio: float = 0.5
  # 색을 뽑은 프레임이 이보다 적은 Track은 묶음을 만들 때 쓰지 않는다
  min_samples: int = 5
  # 투표 전에 색 특징을 고르게 할 때 보는 프레임 수(홀수)
  smooth_frames: int = 11
  # Track 안에서 팀이 바뀐 것으로 보려면 바뀌기 전과 뒤가 각각 이만큼
  # (프레임 수) 이어져야 한다
  switch_min_frames: int = 10
  # 묶음 수: 두 팀과 그 외
  clusters: int = 3


def _feature_of_lab(lab) -> np.ndarray:
  """Lab 화소들(N x 3, 0~255)의 색 특징.

  [어두운 화소 비율, 밝은 화소 비율, 평균 a, 평균 b]. 비율은 0~100,
  a·b는 무채색이 0이다. 가운데값 하나보다 가림과 그늘에 덜 흔들리고,
  줄무늬 옷(심판)은 어두운 화소와 밝은 화소가 함께 많아 구별된다.
  """
  lab = lab.astype(np.float32)
  lightness = lab[:, 0]
  return np.array(
    [
      100.0 * np.mean(lightness < _DARK),
      100.0 * np.mean(lightness > _BRIGHT),
      _CHROMA_WEIGHT * (np.mean(lab[:, 1]) - 128.0),
      _CHROMA_WEIGHT * (np.mean(lab[:, 2]) - 128.0),
    ],
    np.float32,
  )


def torso_feature(image, box) -> Optional[np.ndarray]:
  """박스의 상의 영역 색 특징. 영역이 너무 작으면 None."""
  region = crop_region(image, box, 0.2, 0.5, 0.25, 0.75)
  if region.shape[0] < 4 or region.shape[1] < 4:
    return None
  lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).reshape(-1, 3)
  return _feature_of_lab(lab)


def _scaled(features):
  return np.asarray(features, np.float32)


def _kmeans(points, k, rounds=30):
  """묶음 중심을 구한다. 시작점을 정해진 방법으로 골라 결과가 늘 같다."""
  centers = [points[np.argmin(points[:, 0])]]
  while len(centers) < k:
    distance = np.min(
      [np.linalg.norm(points - c, axis=1) for c in centers], axis=0
    )
    centers.append(points[np.argmax(distance)])
  centers = np.array(centers, np.float32)
  for _ in range(rounds):
    labels = np.argmin(
      np.linalg.norm(points[:, None] - centers[None], axis=2), axis=1
    )
    updated = np.array([
      points[labels == i].mean(axis=0) if (labels == i).any()
      else centers[i]
      for i in range(k)
    ])
    if np.allclose(updated, centers):
      break
    centers = updated
  return centers


def _feature_of_rgb(color):
  """설정의 유니폼 색 [R, G, B] 한 가지로만 된 옷의 색 특징."""
  pixel = np.uint8([[list(color)[::-1]]])  # RGB → BGR
  return _feature_of_lab(cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0])


class TeamModel:
  """묶음 중심과 묶음별 팀 이름."""

  def __init__(self, centers, names):
    self.centers = centers  # _scaled 공간
    self.names = names  # 묶음 번호 → 팀 키 또는 OTHER

  def classify(self, feature) -> str:
    distance = np.linalg.norm(self.centers - _scaled(feature), axis=1)
    return self.names[int(np.argmin(distance))]

  def describe(self):
    """확인용: 묶음별 팀 이름과 대표 색 특징."""
    return [
      {
        "team": name,
        "dark_percent": round(float(center[0]), 1),
        "bright_percent": round(float(center[1]), 1),
        "a": round(float(center[2] / _CHROMA_WEIGHT), 1),
        "b": round(float(center[3] / _CHROMA_WEIGHT), 1),
      }
      for name, center in zip(self.names, self.centers)
    ]


def fit_teams(
  track_features: Dict[int, Sequence],
  track_weights: Dict[int, float],
  team_colors: Optional[Dict[str, Sequence]] = None,
  settings: TeamSettings = TeamSettings(),
) -> Optional[TeamModel]:
  """Track들의 색으로 팀 묶음을 만든다.

  track_features: Track 번호 → 프레임별 색 특징 목록.
  track_weights: Track 번호 → 화면에 잡힌 시간(초). 묶음의 크기를
  재는 데 쓴다.
  team_colors: 팀 키 → 유니폼 색 [R, G, B] 목록(경기 설정). 두 팀
  모두 색이 있을 때만 쓴다.
  Track이 묶음 수보다 적으면 None.
  """
  ids = [
    i for i, f in track_features.items() if len(f) >= settings.min_samples
  ]
  if len(ids) < settings.clusters:
    return None
  medians = np.array(
    [np.median(np.asarray(track_features[i]), axis=0) for i in ids]
  )
  points = _scaled(medians)
  centers = _kmeans(points, settings.clusters)
  labels = np.argmin(
    np.linalg.norm(points[:, None] - centers[None], axis=2), axis=1
  )

  names = [OTHER] * settings.clusters
  colors = team_colors or {}
  if len(colors) >= 2 and all(len(c) > 0 for c in colors.values()):
    # 팀마다 설정한 색에 가장 가까운 묶음을 고른다. 가까운 순서로
    # 정해 두 팀이 같은 묶음을 갖지 않게 한다.
    pairs = sorted(
      (
        min(
          np.linalg.norm(centers[i] - _feature_of_rgb(c))
          for c in team
        ),
        i,
        key,
      )
      for key, team in colors.items()
      for i in range(settings.clusters)
    )
    taken = set()
    for _, i, key in pairs:
      if key not in names and i not in taken:
        names[i] = key
        taken.add(i)
  else:
    seconds = Counter()
    for label, track_id in zip(labels, ids):
      seconds[int(label)] += track_weights.get(track_id, 0.0)
    for key, (i, _) in zip(AUTO_TEAM_KEYS, seconds.most_common()):
      names[i] = key
  return TeamModel(centers, names)


def _smooth(features, window):
  """프레임별 색 특징을 앞뒤 프레임과의 가운데값으로 고르게 한다.

  한두 프레임의 가림(스틱, 다른 선수, 머리카락)이 표를 바꾸지 않게
  한다.
  """
  features = np.asarray(features, np.float32)
  if window <= 1 or len(features) < 3:
    return features
  half = window // 2
  return np.array([
    np.median(features[max(0, i - half) : i + half + 1], axis=0)
    for i in range(len(features))
  ])


def frame_teams(features, model: TeamModel, settings=TeamSettings()):
  """프레임별 팀 이름 목록(색 특징을 고르게 한 뒤 분류)."""
  return [
    model.classify(f) for f in _smooth(features, settings.smooth_frames)
  ]


def find_team_switch(labels, settings=TeamSettings()) -> Optional[int]:
  """Track 안에서 팀이 바뀌는 자리를 찾는다.

  labels: 프레임별 팀 이름. 추적이 한 선수에서 다른 팀 선수로 옮겨
  붙으면 앞쪽은 한 팀, 뒤쪽은 다른 팀으로 나온다. 그 경계의 위치 k를
  돌려준다(앞 = labels[:k], 뒤 = labels[k:]). 없으면 None.

  경계 바로 앞의 switch_min_frames장과 바로 뒤의 switch_min_frames장이
  각각 min_vote_ratio 이상 한 팀이고 두 팀이 서로 달라야 한다.
  "그 외"와 미상 프레임은 세지 않고 건너뛴다. 여러 번 바뀐 Track은
  가장 또렷한 자리 하나를 돌려주므로, 나눈 조각에 다시 적용한다.
  """
  where = [
    i for i, label in enumerate(labels) if label not in (OTHER, UNKNOWN)
  ]
  seq = [labels[i] for i in where]
  need = settings.switch_min_frames
  enough = settings.min_vote_ratio * need
  best, best_score = None, 0
  for j in range(need, len(seq) - need + 1):
    left = Counter(seq[j - need : j])
    right = Counter(seq[j : j + need])
    before, before_count = left.most_common(1)[0]
    after, after_count = right.most_common(1)[0]
    if before == after or before_count < enough or after_count < enough:
      continue
    if before_count + after_count > best_score:
      best, best_score = where[j], before_count + after_count
  return best


def vote_team(
  features: Sequence,
  model: Optional[TeamModel],
  settings: TeamSettings = TeamSettings(),
) -> dict:
  """Track 한 개의 팀을 프레임 투표로 정한다.

  {"team", "confidence", "samples"}를 돌려준다. 득표 비율이 기준에
  못 미치면 team은 unknown이다.

  "그 외" 묶음은 심판뿐 아니라 가려지거나 등번호가 크게 잡힌 선수의
  프레임도 끌어간다. 그래서 두 팀 사이의 표만으로 팀을 정하고,
  "그 외" 표가 절반을 넘지 않는지만 따로 본다. "그 외"로 확정하려면
  전체 표의 기준 비율 이상이어야 한다.
  """
  if model is None or len(features) == 0:
    return {"team": UNKNOWN, "confidence": 0.0, "samples": len(features)}
  votes = Counter(frame_teams(features, model, settings))
  total = len(features)
  other_ratio = votes.pop(OTHER, 0) / total
  if other_ratio >= settings.min_vote_ratio or not votes:
    name, ratio = OTHER, other_ratio
  else:
    name, count = votes.most_common(1)[0]
    ratio = count / sum(votes.values())
    if other_ratio >= settings.max_other_ratio:
      name = UNKNOWN
  return {
    "team": name if ratio >= settings.min_vote_ratio else UNKNOWN,
    "confidence": round(ratio, 3),
    "samples": total,
  }
