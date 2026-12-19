"""사람이 지정한 팀·번호 (수정 내용).

자동 분석이 못 읽은 사람(팀 미상, 미확인)이나 틀리게 읽은 사람의
팀과 번호를 사람이 직접 지정한다. 재생 화면(viewer.py)에서 쓴다.

- 수정 내용은 분석 결과 파일과 따로 `edits.json`에 둔다. 분석을 다시
  돌려도 수정 내용이 남는다.
- 다시 분석하면 Track 번호가 바뀐다. 그래서 수정 대상을 Track 번호가
  아니라 "그 시각 화면의 그 자리"(anchor)로 기억하고, 적용할 때 그
  자리의 Track을 다시 찾는다.
- 같은 팀·번호로 지정한 Track은 한 사람으로 합친다. 자동으로 같은
  팀·번호가 된 사람도 거기에 합친다.
- 사람이 지정한 값의 상태는 CONFIRMED다. 자동 결과는 여전히
  CONFIRMED_CANDIDATE까지만 올라간다.
"""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

from .identity import CONFIRMED, MANUAL, IdentitySettings, build_segments
from .identity import status_rank
from .person_detector import iou

VERSION = 1
# anchor의 시각과 이만큼(초) 안에 있는 박스만 같은 자리로 본다
_TIME_TOLERANCE = 0.15
# anchor의 박스와 이만큼 겹쳐야 같은 사람으로 본다
_MIN_IOU = 0.5
_NO_TEAM = ("unknown", "other")


class EditError(ValueError):
  """수정 요청이 잘못되었을 때."""


def load_edits(path) -> List[dict]:
  """수정 내용 파일을 읽는다. 없으면 빈 목록."""
  path = Path(path)
  if not path.is_file():
    return []
  data = json.loads(path.read_text(encoding="utf-8"))
  if data.get("version") != VERSION:
    raise EditError(f"모르는 형식의 수정 내용 파일이다: {path}")
  return data["edits"]


def save_edits(path, edits: List[dict]):
  Path(path).write_text(
    json.dumps({"version": VERSION, "edits": edits}, ensure_ascii=False)
    + "\n",
    encoding="utf-8",
  )


def _box_of(item):
  return SimpleNamespace(
    x1=item[0], y1=item[1], x2=item[2], y2=item[3],
    width=item[2] - item[0], height=item[3] - item[1],
  )


def anchor_of(track: dict) -> dict:
  """Track을 다시 찾을 자리: 가운데 프레임의 시각과 박스."""
  item = track["boxes"][len(track["boxes"]) // 2]
  return {"time_sec": item["time_sec"], "box": list(item["box"])}


def find_track(tracks: List[dict], anchor: dict) -> Optional[int]:
  """anchor의 시각·자리에 있는 Track 번호. 없으면 None."""
  time_sec = anchor["time_sec"]
  target = _box_of(anchor["box"])
  best, best_overlap = None, _MIN_IOU
  for track in tracks:
    if time_sec < track["start_sec"] - _TIME_TOLERANCE:
      continue
    if time_sec > track["end_sec"] + _TIME_TOLERANCE:
      continue
    item = min(
      track["boxes"], key=lambda b: abs(b["time_sec"] - time_sec)
    )
    if abs(item["time_sec"] - time_sec) > _TIME_TOLERANCE:
      continue
    overlap = iou(target, _box_of(item["box"]))
    if overlap >= best_overlap:
      best, best_overlap = track["track_id"], overlap
  return best


def resolve(result: dict, edits: List[dict]) -> Dict[int, dict]:
  """Track 번호 → 사람이 지정한 {"team", "number"}.

  같은 Track에 수정이 여러 번 있으면 나중 것이 이긴다. 자리를 찾지
  못한 수정은 건너뛴다(분석 구간이 달라진 경우 등).
  """
  assigned = {}
  for edit in edits:
    for anchor in edit["anchors"]:
      track_id = find_track(result["tracks"], anchor)
      if track_id is not None:
        assigned[track_id] = {
          "team": edit["team"], "number": edit["number"],
        }
  return assigned


def _check(result, track_ids, team=None, number=None):
  known = {t["track_id"] for t in result["tracks"]}
  if not track_ids or any(i not in known for i in track_ids):
    raise EditError("없는 Track을 지정했다")
  names = result.get("teams", {}).get("names", {})
  if team is not None and team not in names:
    raise EditError(f"없는 팀을 지정했다: {team!r}")
  if number is not None:
    if isinstance(number, bool) or not isinstance(number, int):
      raise EditError("번호는 정수여야 한다")
    if not 0 <= number <= 99:
      raise EditError("번호는 0~99여야 한다")


def assign(result, edits, track_ids, team, number) -> List[dict]:
  """Track들에 팀·번호를 지정한 새 수정 목록을 돌려준다.

  number가 None이면 팀만 지정한다.
  """
  _check(result, track_ids, team, number)
  if team is None:
    raise EditError("팀을 지정해야 한다")
  by_id = {t["track_id"]: t for t in result["tracks"]}
  return edits + [{
    "anchors": [anchor_of(by_id[i]) for i in track_ids],
    "team": team,
    "number": number,
  }]


def clear(result, edits, track_ids) -> List[dict]:
  """Track들에 걸린 지정을 없앤 새 수정 목록을 돌려준다."""
  _check(result, track_ids)
  targets = set(track_ids)
  kept = []
  for edit in edits:
    anchors = [
      a for a in edit["anchors"]
      if find_track(result["tracks"], a) not in targets
    ]
    if anchors:
      kept.append({**edit, "anchors": anchors})
  return kept


def apply_edits(
  result: dict, edits: List[dict], label,
  settings: IdentitySettings = IdentitySettings(),
) -> dict:
  """수정 내용을 반영한 결과(사람 목록이 바뀐 사본)를 돌려준다.

  label: (사람, 팀 이름표) → 이름표를 만드는 함수(m5.person_label).
  원래 result는 바꾸지 않는다.
  """
  assigned = resolve(result, edits)
  if not assigned:
    return result
  tracks = [dict(t) for t in result["tracks"]]
  by_id = {t["track_id"]: t for t in tracks}

  manual, groups, placed = {}, [], set()

  def place(track_id, origin):
    choice = assigned[track_id]
    key = (choice["team"], choice["number"])
    if choice["number"] is None:
      key += (origin,)  # 팀만 지정한 것끼리는 합치지 않는다
    group = manual.setdefault(key, {
      "team": choice["team"], "number": choice["number"],
      "entries": [], "manual": True,
    })
    group["entries"].append(
      {"track_id": track_id, "source": MANUAL, "status": CONFIRMED}
    )
    placed.add(track_id)

  for person in result.get("people", []):
    rest = []
    for entry in person["tracks"]:
      if entry["track_id"] in assigned:
        place(entry["track_id"], ("person", person["person_id"]))
      else:
        rest.append(dict(entry))
    if rest:
      groups.append({
        "team": person["team"], "number": person["number"],
        "entries": rest, "manual": False,
      })
  # 사람으로 묶이지 않았던 Track(빙판 밖, 너무 짧은 것)을 지정한 경우
  for track_id in assigned:
    if track_id not in placed:
      place(track_id, ("track", track_id))

  # 자동으로 같은 팀·번호가 된 사람은 지정한 사람에 합친다.
  merged = []
  for group in groups:
    key = (group["team"], group["number"])
    target = manual.get(key) if group["number"] is not None else None
    if target is not None and group["team"] not in _NO_TEAM:
      target["entries"].extend(group["entries"])
    else:
      merged.append(group)

  people = []
  for group in list(manual.values()) + merged:
    members = sorted(
      (by_id[e["track_id"]] for e in group["entries"]),
      key=lambda t: t["start_sec"],
    )
    # 사람이 지정한 사람은 구간이 짧아도 버리지 않는다.
    rule = replace(settings, min_segment_sec=0.0) if group["manual"] \
      else settings
    segments = build_segments(
      [
        SimpleNamespace(
          track_id=t["track_id"], start_sec=t["start_sec"],
          end_sec=t["end_sec"], scene_type=t.get("scene_type", "wide"),
        )
        for t in members
      ],
      group["entries"], rule,
    )
    if not segments:
      continue
    people.append({
      "team": group["team"],
      "number": group["number"],
      "status": max(
        (e["status"] for e in group["entries"]), key=status_rank
      ),
      "manual": group["manual"],
      "tracks": sorted(
        group["entries"], key=lambda e: by_id[e["track_id"]]["start_sec"]
      ),
      "segments": segments,
    })

  people.sort(key=lambda p: (
    p["number"] is None,
    str(p["team"]),
    p["number"] if p["number"] is not None else 0,
    -sum(s["end_sec"] - s["start_sec"] for s in p["segments"]),
  ))
  names = result.get("teams", {}).get("names", {})
  for track in tracks:
    track["person_id"] = None
  for index, person in enumerate(people, start=1):
    person["person_id"] = index
    person["label"] = label(person, names)
    for entry in person["tracks"]:
      by_id[entry["track_id"]]["person_id"] = index
  return {**result, "tracks": tracks, "people": people}
