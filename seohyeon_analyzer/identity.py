"""S7 신원 확정과 S8 사람별 태그.

같은 사람의 Track 조각들을 하나의 사람으로 묶고, 사람마다 등장
구간을 만든다.

묶는 근거(우선순위 순):

1. 등번호: 같은 팀에서 같은 번호로 읽힌 Track은 한 사람이다.
   확정된 번호와, 3장 이상 읽힌 약한 번호만 근거로 쓴다. 한두 장만
   읽힌 번호와 로스터에 없는 번호는 묶는 근거로 쓰지 않는다(로고나
   광고 글자를 잘못 읽은 것일 수 있다).
2. 시간·위치 연속성: Track이 끝난 자리 근처에서 곧바로 시작한
   Track이 하나뿐이면 같은 사람으로 잇는다(번호 전파). 끝난 Track과
   시작한 Track이 서로 유일한 짝일 때만 잇는다.

외형 유사도로는 묶지 않는다. 같은 팀 선수는 겉모습이 거의 같다.

원칙: 틀리게 묶는 것보다 묶지 않는 쪽을 택한다. 번호를 모르는
Track은 "미확인 인물"로 남긴다. 자동 결과는 CONFIRMED_CANDIDATE
까지만 올린다.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from . import jersey

UNKNOWN = "UNKNOWN"
CANDIDATE = "CANDIDATE"
CONFIRMED_CANDIDATE = "CONFIRMED_CANDIDATE"
REVIEW_NEEDED = "REVIEW_NEEDED"

READ = "read"
PROPAGATED = "propagated"
NONE = "none"

# 여러 구간을 합칠 때는 가장 약한 근거의 상태를 따른다.
# 사람이 직접 지정한 값(edits.py). 자동 결과에는 쓰지 않는다.
CONFIRMED = "CONFIRMED"
MANUAL = "manual"
_RANK = {
  REVIEW_NEEDED: 0, UNKNOWN: 1, CANDIDATE: 2, CONFIRMED_CANDIDATE: 3,
  CONFIRMED: 4,
}


def status_rank(status) -> int:
  """상태의 순위. 클수록 근거가 강하다."""
  return _RANK[status]
_NO_TEAM = ("unknown", "other")


@dataclass(frozen=True)
class IdentitySettings:
  # Track이 끝난 뒤 이 시간 안에 시작한 Track만 이어 볼 대상이다
  max_link_gap_sec: float = 1.5
  # 끝난 자리와 시작한 자리의 거리가 사람 키의 이 배수 이하여야 한다
  max_link_distance: float = 1.0
  # 약한 번호는 이만큼 읽혔을 때만 묶는 근거로 쓴다
  min_candidate_reads: int = 3
  # 같은 사람의 Track이 이 시간 넘게 겹치면 충돌로 본다
  conflict_overlap_sec: float = 0.3
  # 같은 사람의 구간 사이가 이보다 짧으면 한 구간으로 합친다
  merge_gap_sec: float = 2.0
  # 이보다 짧은 구간은 버린다
  min_segment_sec: float = 1.0


@dataclass
class TrackInfo:
  """묶기에 쓰는 Track 한 개의 정보."""

  track_id: int
  start_sec: float
  end_sec: float
  first_box: tuple
  last_box: tuple
  scene_type: str = "wide"
  team: str = "unknown"
  number: Optional[int] = None
  number_status: str = jersey.UNKNOWN
  number_reads: int = 0
  min_candidate_reads: int = 3

  @property
  def has_number(self) -> bool:
    """이 Track의 번호를 사람을 묶는 근거로 쓸 수 있는지."""
    if self.number is None:
      return False
    if self.number_status == jersey.CONFIRMED:
      return True
    return (
      self.number_status == jersey.WEAK
      and self.number_reads >= self.min_candidate_reads
    )

  @property
  def key(self):
    """번호로 정해지는 사람의 이름표. 번호가 없으면 None."""
    if not self.has_number:
      return None
    team = None if self.team in _NO_TEAM else self.team
    return (team, self.number)


def _center(box):
  return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _teams_compatible(a: TrackInfo, b: TrackInfo) -> bool:
  if a.team in _NO_TEAM or b.team in _NO_TEAM:
    # "그 외"(심판 등)와 팀 선수는 잇지 않는다.
    return a.team == b.team or "unknown" in (a.team, b.team)
  return a.team == b.team


def find_links(tracks: List[TrackInfo], settings=IdentitySettings()):
  """시간·위치로 확실히 이어지는 Track 쌍 (앞 번호, 뒤 번호) 목록.

  앞 Track의 유일한 후보가 뒤 Track이고, 뒤 Track의 유일한 후보가
  앞 Track일 때만 잇는다.
  """
  successors: Dict[int, list] = {t.track_id: [] for t in tracks}
  predecessors: Dict[int, list] = {t.track_id: [] for t in tracks}
  for a in tracks:
    for b in tracks:
      gap = b.start_sec - a.end_sec
      if a.track_id == b.track_id or gap <= 0:
        continue
      if gap > settings.max_link_gap_sec:
        continue
      if not _teams_compatible(a, b):
        continue
      if a.key is not None and b.key is not None and a.key != b.key:
        continue
      (ax, ay), (bx, by) = _center(a.last_box), _center(b.first_box)
      height = max(
        a.last_box[3] - a.last_box[1], b.first_box[3] - b.first_box[1]
      )
      distance = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
      if distance > settings.max_link_distance * height:
        continue
      successors[a.track_id].append(b.track_id)
      predecessors[b.track_id].append(a.track_id)
  return sorted(
    (a, later[0])
    for a, later in successors.items()
    if len(later) == 1 and len(predecessors[later[0]]) == 1
  )


def _overlap(a: TrackInfo, b: TrackInfo) -> float:
  return min(a.end_sec, b.end_sec) - max(a.start_sec, b.start_sec)


class _Groups:
  """Track을 묶음으로 합쳐 나간다. 묶음마다 번호 이름표는 하나까지."""

  def __init__(self, tracks):
    self.members = {t.track_id: [t] for t in tracks}
    self.group_of = {t.track_id: t.track_id for t in tracks}

  def group(self, track_id):
    return self.members[self.group_of[track_id]]

  def keys(self, track_id):
    return {t.key for t in self.group(track_id) if t.key is not None}

  def merge(self, a, b):
    root, other = self.group_of[a], self.group_of[b]
    if root == other:
      return
    for track in self.members.pop(other):
      self.group_of[track.track_id] = root
      self.members[root].append(track)


def build_identities(
  tracks: List[TrackInfo], settings: IdentitySettings = IdentitySettings()
) -> List[dict]:
  """Track들을 사람으로 묶어 사람 목록을 돌려준다.

  사람마다: {"person_id", "team", "number", "status", "tracks":
  [{"track_id", "source", "status"}], "segments": [...]}.
  번호가 있는 사람이 먼저 오고, 미확인 인물은 화면에 잡힌 시간이
  긴 순서다.
  """
  for track in tracks:
    track.min_candidate_reads = settings.min_candidate_reads
  groups = _Groups(tracks)

  # 1. 같은 팀·같은 번호로 읽힌 Track을 묶는다.
  first_with_key = {}
  for track in tracks:
    if track.key is None:
      continue
    if track.key in first_with_key:
      groups.merge(first_with_key[track.key], track.track_id)
    else:
      first_with_key[track.key] = track.track_id

  # 2. 시간·위치로 이어지는 Track을 잇는다. 번호가 서로 다른 묶음은
  #    잇지 않고, 이으면 같은 시각에 겹치는 Track이 생기는 경우도
  #    잇지 않는다.
  for a, b in find_links(tracks, settings):
    if len(groups.keys(a) | groups.keys(b)) > 1:
      continue
    clash = any(
      _overlap(x, y) > settings.conflict_overlap_sec
      for x in groups.group(a)
      for y in groups.group(b)
    )
    if not clash:
      groups.merge(a, b)

  people = []
  for members in groups.members.values():
    members = sorted(members, key=lambda t: t.start_sec)
    keys = {t.key for t in members if t.key is not None}
    key = next(iter(keys)) if keys else None

    # 충돌 검사: 같은 번호가 같은 시각에 두 Track에 붙었다.
    conflicted = set()
    for i, x in enumerate(members):
      for y in members[i + 1:]:
        if _overlap(x, y) > settings.conflict_overlap_sec:
          conflicted.update((x.track_id, y.track_id))

    entries = []
    for track in members:
      if track.track_id in conflicted:
        source = READ if track.has_number else PROPAGATED
        status = REVIEW_NEEDED
      elif track.has_number:
        source = READ
        status = (
          CONFIRMED_CANDIDATE
          if track.number_status == jersey.CONFIRMED else CANDIDATE
        )
      elif key is not None:
        source, status = PROPAGATED, CANDIDATE
      else:
        source, status = NONE, UNKNOWN
      entries.append(
        {"track_id": track.track_id, "source": source, "status": status}
      )

    teams = [t.team for t in members if t.team not in _NO_TEAM]
    team = max(set(teams), key=teams.count) if teams else (
      "other" if all(t.team == "other" for t in members) else "unknown"
    )
    people.append({
      # 번호를 읽은 Track의 팀을 모르면 사람의 팀도 모르는 것으로 둔다.
      "team": (key[0] or "unknown") if key else team,
      "number": key[1] if key else None,
      "status": max((e["status"] for e in entries), key=_RANK.get),
      "tracks": entries,
      "segments": build_segments(members, entries, settings),
    })

  people = [p for p in people if p["segments"]]
  people.sort(key=lambda p: (
    p["number"] is None,
    str(p["team"]),
    p["number"] if p["number"] is not None else 0,
    -sum(s["end_sec"] - s["start_sec"] for s in p["segments"]),
  ))
  for index, person in enumerate(people, start=1):
    person["person_id"] = index
  return people


def build_segments(members, entries, settings=IdentitySettings()):
  """한 사람의 Track들을 등장 구간으로 정리한다.

  사이가 짧은 구간은 합치고 너무 짧은 구간은 버린다. 합친 구간의
  상태는 가장 약한 근거를 따른다.
  """
  status_of = {e["track_id"]: e for e in entries}
  segments = []
  for track in sorted(members, key=lambda t: t.start_sec):
    entry = status_of[track.track_id]
    last = segments[-1] if segments else None
    if last and track.start_sec - last["end_sec"] <= settings.merge_gap_sec:
      last["end_sec"] = max(last["end_sec"], track.end_sec)
      last["track_ids"].append(track.track_id)
      last["status"] = min(last["status"], entry["status"], key=_RANK.get)
      if entry["source"] in (READ, MANUAL) and last["source"] != MANUAL:
        last["source"] = entry["source"]
    else:
      segments.append({
        "start_sec": track.start_sec,
        "end_sec": track.end_sec,
        "scene_type": track.scene_type,
        "status": entry["status"],
        "source": entry["source"],
        "track_ids": [track.track_id],
      })
  return [
    s for s in segments
    if s["end_sec"] - s["start_sec"] >= settings.min_segment_sec
  ]
